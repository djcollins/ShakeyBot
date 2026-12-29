"""H512 JAX steps share model construction, White POV and export with the file trainer."""
from collections import deque
import json
import math
import os
from pathlib import Path
import time
import numpy as np

from training import halfkp_train as hp
from .common import atomic, check, save, sha, uses_factorisation
from .source import DTYPE
from . import comparison


# HalfKP index = 640 * own_king_square + 64 * relative_piece + piece_square.
# Use the same table after orientation for White and Black. Form one table
# before the sparse gather, never a second [batch, 2, 30, hidden] tensor.
PIECE_SQUARES = hp.FEATURE_COUNT // 64


def fold(params):
    """Merge the training-only table in float32. Works with NumPy and JAX."""
    if "psqt" not in params:
        return params
    plain = params.copy()
    shared = plain.pop("psqt")
    residual = plain["w1"]
    check(shared.shape == (PIECE_SQUARES, residual.shape[1]) and
          residual.shape[0] == hp.FEATURE_COUNT, "Invalid HalfKP factor dimensions")
    plain["w1"] = (residual.reshape(64, *shared.shape) + shared).reshape(residual.shape)
    return plain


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
        self.factorised=uses_factorisation(cfg)
        self.heads=cfg["version"]==4
        self.trained_per_head=np.zeros(hp.HEAD_COUNT,dtype=np.int64)
        self.params,plain_forward=hp.build_halfkp_model(jax,jnp,cfg["seed"],cfg["hidden"],0,0,
                                                        "materialized",material_heads=self.heads)
        if self.factorised:
            # Preserve the control's random keys and effective initial weights.
            self.params["psqt"]=jnp.zeros((PIECE_SQUARES,cfg["hidden"]),dtype=jnp.float32)

        def forward(p,i,m,s):
            return plain_forward(fold(p),i,m,s)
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
            counts=None
            if self.heads:
                # Count only committed examples. Padding always has a zero mask.
                m=inputs[1]
                pieces=jnp.sum(m,axis=2,dtype=jnp.int32)
                ids=(pieces[:,0]+1)//8
                valid=(pieces[:,0]==pieces[:,1]) & (jnp.max(m,axis=(1,2))<=1)
                real=valid & (jnp.arange(self.batch)<n)
                counts=jnp.sum(real[:,None] & (ids[:,None]==jnp.arange(hp.HEAD_COUNT)),axis=0)
            return optax.apply_updates(p,updates),opt,value,counts
        self.step=jax.jit(step,donate_argnums=(0,1))
        self.predict=jax.jit(forward)
        self.predict_plain=jax.jit(plain_forward)
        if self.heads:
            self.predict_all=jax.jit(lambda p,i,m,s: plain_forward(fold(p),i,m,s,all_heads=True))

    def load_control(self,cfg):
        from .verify import checkpoint_parameters
        control=cfg["baseline"]
        path=Path(control["path"])
        check(sha(path)==control["checkpoint"],"Frozen E1 checkpoint changed")
        e1=dict(version=2,hidden=cfg["hidden"],factorisation=cfg["factorisation"])
        with np.load(path,allow_pickle=False) as data:
            self.control=self.jax.device_put(checkpoint_parameters(data,e1,control))

    def record_step(self,loss,n,counts):
        if self.heads:
            values=np.asarray(counts)
            check(int(values.sum())==n,"Invalid HalfKP masks or head counts")
            self.trained_per_head+=values
        return float(loss)*n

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
            self.params,self.opt,loss,counts=self.step(self.params,self.opt,inputs,np.int32(n))
            dispatched.append((loss,n,counts))
            total+=n
            nsteps+=1
            if len(dispatched)>=2:
                losses+=self.record_step(*dispatched.popleft())
        for item in dispatched:
            losses+=self.record_step(*item)
        self.jax.block_until_ready((self.params,self.opt))
        check(math.isfinite(losses),"Nonfinite loss. Stopping before checkpoint.")
        self.carry=carry
        return nsteps,total,losses

    def evaluate(self,rows,metrics):
        for start in range(0,len(rows),self.batch):
            data=rows[start:start+self.batch]
            i,m,s,_=self.inputs(data)
            if "comparison" in metrics:
                scores=np.asarray(self.predict_all(self.params,i,m,s))[:len(data)]
                started=time.monotonic()
                control=np.asarray(self.predict(self.control,i,m,s))[:len(data)]
                metrics["comparison"]["e1_seconds"]+=time.monotonic()-started
                pred=comparison.update(metrics["comparison"],data,scores,control)
                update_metrics(metrics["e1"],control,data)
            else:
                pred=np.asarray(self.predict(self.params,i,m,s))[:len(data)]
            update_metrics(metrics,pred,data)

    def checkpoint(self,root,run_id,state):
        # Keep two independent generations. No executable pickle payloads.
        slot=(state["generation"]+1)%2
        path=root/f"checkpoint-{slot}.npz"
        meta=dict(state,generation=state["generation"]+1,run=run_id)
        if self.heads:
            check(int(self.trained_per_head.sum())==state["trained"],"Training head counts differ")
            meta.update(head_mapping=hp.HEAD_MAPPING,trained_per_head=self.trained_per_head.tolist())
        tree=self.jax.device_get((self.params,self.opt))
        leaves=self.jax.tree_util.tree_leaves(tree)
        check(all(np.isfinite(x).all() for x in leaves),"Invalid model or Adam state")
        with atomic(path) as stream:
            if self.factorised:
                # Named parameter arrays let the verifier read a frozen model
                # without depending on the optimiser or the JAX flatten order.
                meta["optimizer_paths"]=self.optimizer_paths()
                np.savez(stream,*self.jax.tree_util.tree_leaves(tree[1]),**tree[0],
                         metadata=json.dumps(meta,allow_nan=False),carry=self.carry)
            else:
                np.savez(stream,*leaves,metadata=json.dumps(meta,allow_nan=False),carry=self.carry)
        ref=dict(generation=meta["generation"],sha256=sha(path),run=run_id)
        save(path.with_suffix(".json"),ref)
        state["generation"]=meta["generation"]
        return ref["sha256"]

    def optimizer_paths(self):
        util=self.jax.tree_util
        return [util.keystr(path) for path,_ in util.tree_leaves_with_path(self.opt)]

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
                if self.factorised:
                    paths=self.optimizer_paths()
                    check(meta.pop("optimizer_paths",None)==paths,"Incompatible optimizer layout")
                    # JAX flattens a plain dict by sorted key, then the Optax tuple.
                    names=sorted(self.params)+[f"arr_{i}" for i in range(len(paths))]
                else:
                    names=[f"arr_{i}" for i in range(len(leaves))]
                check(set(cp.files)==set(names)|{"metadata","carry"},"Unexpected checkpoint tensors")
                restored=[]
                for name,expected in zip(names,leaves,strict=True):
                    a=cp[name]
                    check(a.shape==expected.shape and a.dtype==expected.dtype,"Incompatible optimizer state")
                    restored.append(self.jax.device_put(a))
                self.params,self.opt=self.jax.tree_util.tree_unflatten(tree,restored)
                self.carry=cp["carry"]
                check(self.carry.dtype==DTYPE and len(self.carry)<self.batch and
                      len(self.carry)+meta["trained"]==meta["offered"],"Invalid carry")
                check(int(self.opt[0].count)==meta["step"],"Optimizer step mismatch")
                if self.heads:
                    self.trained_per_head=np.asarray(meta.pop("trained_per_head"),dtype=np.int64)
                    check(meta.pop("head_mapping")==hp.HEAD_MAPPING and
                          self.trained_per_head.shape==(hp.HEAD_COUNT,) and
                          self.trained_per_head.min()>=0 and self.trained_per_head.sum()==meta["trained"],
                          "Checkpoint head mapping or counts differ")
                return meta,checksum
        check(not refs,"Neither checkpoint is intact")
        return None,None

    def export(self,root,sample):
        tmp=root/"halfkp_model.txt.part"
        effective=fold(self.jax.device_get(self.params))
        check(np.isfinite(effective["w1"]).all(),"Nonfinite folded HalfKP weights")
        hp.export_model(effective,tmp,1200.)
        # Parse the float export one row at a time. Splitting all 21M text
        # tokens into Python objects would overwhelm the streaming budget.
        loaded={}
        with tmp.open(buffering=1024*1024) as f:
            header=hp.HEAD_HEADER if self.heads else "SHAKEYBOT_HALFKP_WP_V1"
            check(f.readline().strip()==header,"Unexpected export format")
            dims=[str(x) for x in self.params["w1"].shape]
            if self.heads:
                dims.extend([str(hp.HEAD_COUNT),hp.HEAD_MAPPING])
            check(f.readline().split()==dims and
                  f.readline().split()==["output_scale_cp","1200"],"Export metadata mismatch")
            for name in ("w1","b1","w2","b2"):
                check(f.readline().strip()==name,"Export tensor order mismatch")
                dest=np.empty(self.params[name].shape,np.float32)
                for row in (dest if dest.ndim==2 else [dest.reshape(-1)]):
                    values=np.fromstring(f.readline(),dtype=np.float32,sep=" ")
                    check(values.shape==row.shape,"Short export tensor")
                    row[:]=values
                check(np.array_equal(dest,effective[name]),f"Export changed {name}")
                loaded[name]=dest
            check(not f.read().strip(),"Unexpected export data")
        sample=sample[:16]
        i,m,s,_=self.inputs(sample)
        # Check identical weights through the same GPU path. For the independent
        # NumPy comparison, match float32 accumulation rather than CUDA's default.
        expected=np.asarray(self.predict(self.params,i,m,s))[:len(sample)]
        reloaded=self.jax.device_put(loaded)
        np.testing.assert_array_equal(np.asarray(self.predict_plain(reloaded,i,m,s))[:len(sample)],expected)
        with self.jax.default_matmul_precision("highest"):
            full_precision=np.asarray(self.predict_plain(reloaded,i,m,s))[:len(sample)]
        actual=hp.predict_numpy(loaded,sample["i"],sample["m"],sample["s"])
        np.testing.assert_allclose(actual,full_precision,rtol=1e-4,atol=2e-5)
        print(f"Export verified. Max default GPU vs FP32 difference: {1200*np.max(np.abs(expected-actual)):.5f} cp",flush=True)
        os.replace(tmp,root/"halfkp_model.txt")
