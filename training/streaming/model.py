"""H512 JAX steps share model construction, White POV and export with the file trainer."""
from collections import deque
import json
import math
import os
import numpy as np

from training import halfkp_train as hp
from .common import atomic, check, save, sha
from .source import DTYPE


def shuffle(rows,seed,volume,window_start):
    # Never depend on worker timing, the number of volumes or speculative reads.
    rng=np.random.Generator(np.random.PCG64([seed,volume,window_start]))
    return rng.permutation(len(rows))


def batches(rows,order,carry,batch,finish):
    """Yield full batches and optionally one final short batch. Sub-batch carry is owned."""
    start=0
    if len(carry):
        take=min(len(rows),batch-len(carry))
        carry=np.concatenate([carry,rows[order[:take]]])
        start=take
        if len(carry)==batch:
            yield carry
            carry=np.empty(0,DTYPE)
    end=start+(len(rows)-start)//batch*batch
    for j in range(start,end,batch):
        yield rows[order[j:j+batch]]
    if end<len(rows):
        carry=rows[order[end:]].copy()
    if finish and len(carry):
        yield carry
        carry=np.empty(0,DTYPE)
    return carry


def update_metrics(metrics,pred,data):
    errors=np.abs(pred.astype(np.float64)-data["y"])*1200
    check(np.isfinite(errors).all(),"Nonfinite validation output")
    buckets=hp.material_bucket_indices_from_halfkp_batch(data["i"],data["m"])
    metrics["sums"]=(np.asarray(metrics["sums"])+np.bincount(buckets,weights=errors,minlength=6)).tolist()
    metrics["counts"]=(np.asarray(metrics["counts"])+np.bincount(buckets,minlength=6)).tolist()


class Model:
    def __init__(self,cfg):
        import jax
        import jax.numpy as jnp
        import optax
        self.jax=jax
        self.device=jax.devices()[0]
        check(self.device.platform=="gpu","CUDA device required. Check WSL JAX configuration.")
        self.batch=cfg["batch"]
        self.params,forward=hp.build_halfkp_model(jax,jnp,cfg["seed"],cfg["hidden"],0,0,"materialized")
        # Match Optax's schedule-based optimizer state, including its step counter.
        tx=optax.adamw(lambda step: jnp.asarray(cfg["lr"],jnp.float32),
                       weight_decay=cfg["weight_decay"])
        self.opt=tx.init(self.params)
        self.carry=np.empty(0,DTYPE)

        def loss(p,i,m,s,y,n):
            losses=optax.huber_loss(forward(p,i,m,s),y,delta=cfg["huber"])
            return jnp.sum(jnp.where(jnp.arange(self.batch)<n,losses,0.0))/n

        def step(p,opt,inputs,n):
            value,g=jax.value_and_grad(loss)(p,*inputs,n)
            updates,opt=tx.update(g,opt,p)
            return optax.apply_updates(p,updates),opt,value
        self.step=jax.jit(step,donate_argnums=(0,1))
        self.predict=jax.jit(forward)

    def inputs(self,data):
        if len(data)<self.batch:
            padded=np.zeros(self.batch,DTYPE)
            padded[:len(data)]=data
            data=padded
        return tuple(self.jax.device_put(np.ascontiguousarray(data[k])) for k in ("i","m","s","y"))

    def train(self,rows,order,finish):
        # Prefetch within this window only. Commit the cursor after all updates finish.
        pending=deque()
        dispatched=deque()
        nsteps=total=0
        losses=0.
        it=batches(rows,order,self.carry,self.batch,finish)
        carry=None
        while True:
            while len(pending)<2 and carry is None:
                try:
                    b=next(it)
                    pending.append((self.inputs(b),len(b)))
                except StopIteration as done:
                    carry=done.value
            if not pending:
                break
            inputs,n=pending.popleft()
            self.params,self.opt,loss=self.step(self.params,self.opt,inputs,np.int32(n))
            dispatched.append((loss,n))
            total+=n
            nsteps+=1
            if len(dispatched)>=2:
                v,count=dispatched.popleft()
                losses+=float(v)*count
        for v,count in dispatched:
            losses+=float(v)*count
        self.jax.block_until_ready((self.params,self.opt))
        check(math.isfinite(losses),"Nonfinite loss. Stopping before checkpoint.")
        self.carry=carry
        return nsteps,total,losses

    def evaluate(self,rows,metrics):
        for start in range(0,len(rows),self.batch):
            data=rows[start:start+self.batch]
            i,m,s,_=self.inputs(data)
            pred=np.asarray(self.predict(self.params,i,m,s))[:len(data)]
            update_metrics(metrics,pred,data)

    def checkpoint(self,root,run_id,state):
        # Keep two independent generations. No executable pickle payloads.
        slot=(state["generation"]+1)%2
        path=root/f"checkpoint-{slot}.npz"
        meta=dict(state,generation=state["generation"]+1,run=run_id)
        tree=self.jax.device_get((self.params,self.opt))
        leaves=self.jax.tree_util.tree_leaves(tree)
        check(all(np.isfinite(x).all() for x in leaves),"Invalid model or Adam state")
        with atomic(path) as stream:
            np.savez(stream,*leaves,metadata=json.dumps(meta,allow_nan=False),carry=self.carry)
        ref=dict(generation=meta["generation"],sha256=sha(path),run=run_id)
        save(path.with_suffix(".json"),ref)
        state["generation"]=meta["generation"]
        return ref["sha256"]

    def restore(self,root,run_id):
        refs=[]
        for path in root.glob("checkpoint-[01].json"):
            ref=json.loads(path.read_text())
            check(ref["run"]==run_id,"Different training settings or archive ledger")
            refs.append((ref["generation"],path.with_suffix(".npz"),ref["sha256"]))
        leaves,tree=self.jax.tree_util.tree_flatten((self.params,self.opt))
        for generation,path,checksum in sorted(refs,reverse=True):
            if not path.exists() or sha(path)!=checksum:
                continue
            with np.load(path,allow_pickle=False) as cp:
                meta=json.loads(str(cp["metadata"]))
                check(meta["generation"]==generation and meta.pop("run")==run_id,
                      "Checkpoint generation or settings mismatch")
                restored=[]
                for n,expected in enumerate(leaves):
                    a=cp[f"arr_{n}"]
                    check(a.shape==expected.shape and a.dtype==expected.dtype,"Incompatible optimizer state")
                    restored.append(self.jax.device_put(a))
                self.params,self.opt=self.jax.tree_util.tree_unflatten(tree,restored)
                self.carry=cp["carry"]
                check(self.carry.dtype==DTYPE and len(self.carry)<self.batch and
                      len(self.carry)+meta["trained"]==meta["offered"],"Invalid carry")
                check(int(self.opt[0].count)==meta["step"],"Optimizer step mismatch")
                return meta,checksum
        check(not refs,"Neither checkpoint is intact")
        return None,None

    def export(self,root,sample):
        tmp=root/"halfkp_model.txt.part"
        hp.export_model(self.jax.device_get(self.params),tmp,1200.)
        # Parse the float export one row at a time. Splitting all 21M text
        # tokens into Python objects would overwhelm the streaming budget.
        loaded={}
        with tmp.open(buffering=1024*1024) as f:
            check(f.readline().strip()=="SHAKEYBOT_HALFKP_WP_V1","Unexpected export format")
            features,hidden=map(int,f.readline().split())
            check((features,hidden)==self.params["w1"].shape and
                  f.readline().split()==["output_scale_cp","1200"],"Export metadata mismatch")
            for name in ("w1","b1","w2","b2"):
                check(f.readline().strip()==name,"Export tensor order mismatch")
                dest=np.empty(self.params[name].shape,np.float32)
                for row in (dest if dest.ndim==2 else [dest.reshape(-1)]):
                    values=np.fromstring(f.readline(),dtype=np.float32,sep=" ")
                    check(values.shape==row.shape,"Short export tensor")
                    row[:]=values
                check(np.array_equal(dest,np.asarray(self.params[name])),f"Export changed {name}")
                loaded[name]=dest
            check(not f.read().strip(),"Unexpected export data")
        sample=sample[:16]
        i,m,s,_=self.inputs(sample)
        # Check identical weights through the same GPU path. For the independent
        # NumPy comparison, match float32 accumulation rather than CUDA's default.
        expected=np.asarray(self.predict(self.params,i,m,s))[:len(sample)]
        reloaded=self.jax.device_put(loaded)
        np.testing.assert_array_equal(np.asarray(self.predict(reloaded,i,m,s))[:len(sample)],expected)
        with self.jax.default_matmul_precision("highest"):
            full_precision=np.asarray(self.predict(reloaded,i,m,s))[:len(sample)]
        actual=hp.predict_numpy(loaded,sample["i"],sample["m"],sample["s"])
        np.testing.assert_allclose(actual,full_precision,rtol=1e-4,atol=2e-5)
        print(f"Export verified. Max default GPU vs FP32 difference: {1200*np.max(np.abs(expected-actual)):.5f} cp",flush=True)
        os.replace(tmp,root/"halfkp_model.txt")
