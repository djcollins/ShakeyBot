"""Offline archive, native encoder, deterministic replay and real GPU regression tests."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zlib

import numpy as np
import py7zr

from training import dataset_contract as dc
from training import halfkp_train as hp
from .common import WORK,save,sha,uses_factorisation,FACTORISATION,A1
from .source import DTYPE,Volume,Encoder,windows
from .model import Model,batches,fold,shuffle
from .verify import checkpoint_parameters,reference,quantisation_check,integer_reference,rounded_cp
from .__main__ import main

DATA=(Path(__file__).parents[1]/"tests/golden_valid.csv").read_text().splitlines()[1:]
CHECK="Q6k/8/8/8/8/8/8/K7 b - - 0 1,29.99"


def fixture(path,number=1,legacy=False):
    # Add representative legal rows until both deterministic splits are populated.
    import chess
    import random
    rng=random.Random(number)
    board=chess.Board()
    rows=[CHECK]*3
    for _ in range(240):
        if board.is_game_over():
            board=chess.Board()
        board.push(rng.choice(list(board.legal_moves)))
        if not board.is_game_over():
            rows.append(board.fen()+",0.42")
    rows.extend([CHECK]*4)
    seen={}
    mask=0
    forced=0
    for j,r in enumerate(rows):
        fen=r.split(",")[0]
        seen[fen]=seen.get(fen,0)+1
        mask|=int(seen[fen]>4)<<j
        if seen[fen]<=4 and dc.is_validation_position(fen,50,True):
            forced+=1
    assert forced
    policy=dict(version=1,identity="all six FEN fields",spread_cp=100,depth=6,
                scope="one volume",pov="white",reset="ucinewgame per position",mate_cp=3000)
    meta=dict(dataset_id=f"test-{number}",producer="ShakeyBotData",rows=len(rows),parts=[],
              corrections=dict(policy=policy),config=dict(depth=4,skip=8))
    with py7zr.SevenZipFile(path,"x") as out:
        def add(name,payload):
            out.writestr(payload,name)
            return dict(size=len(payload),sha256=hashlib.sha256(payload).hexdigest(),
                        crc=f"{zlib.crc32(payload):08X}")
        for i,part in enumerate((rows[:71],rows[71:])):
            name=f"positions_{i:06d}.csv"
            ref=add(name,("board,cp\n"+"\n".join(part)+"\n").encode())
            meta["parts"].append(dict(rows=len(part),files={name:ref}))
        if not legacy:
            name="skip_after_four_v1.bin"
            ref=add(name,mask.to_bytes((len(rows)+7)//8,"little"))
            meta["selection"]=dict(name=name,version=1,order="source-lsb0",limit=4,skipped=mask.bit_count(),**ref)
        add("provenance.json",json.dumps(meta).encode())
    path.with_suffix(".7z.sha256").write_text(sha(path)+"  "+path.name+"\n")
    return dict(path=str(path),sha256=sha(path)),rows


class Streaming(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)

    def test_native_full_parity(self):
        rows=DATA+[CHECK,"7k/6Q1/6K1/8/8/8/8/8 b - - 0 1,30","7k/5Q2/6K1/8/8/8/8/8 b - - 0 1,0"]
        rows.append("8/8/8/8/8/6k1/6q1/7K w - - 0 1,-30")
        self.parity(rows)
        terminal=("\n".join(rows[-4:])+"\n").encode()
        _,_,counts=Encoder(0)(("test",0,4,terminal,bytes(4)))
        self.assertEqual(list(counts[6:9]),[2,1,1])
        with self.assertRaisesRegex(ValueError,"stalemate"):
            Encoder(0)(("bad",0,1,b"7k/5Q2/6K1/8/8/8/8/8 b - - 0 1,1\n",b"\0"))

    def parity(self,rows):
        raw=("\n".join(rows)+"\n").encode()
        for mode in (0,1,2):
            _,encoded,counts=Encoder(mode)(("test",0,len(rows),raw,bytes(len(rows))))
            at=0
            for line in rows:
                fen,value=dc.parse_csv_row(line)
                for variant,sign in dc.symmetry_variants(fen,True):
                    if dc.is_validation_position(variant,50,True)!=(mode!=1):
                        continue
                    i,m,s=hp.encode_fen_halfkp(variant)
                    a=encoded[at]
                    np.testing.assert_array_equal(a["i"],i)
                    np.testing.assert_array_equal(a["m"],m)
                    self.assertEqual(a["s"],s)
                    self.assertEqual(a["y"],np.float32(max(-12,min(12,sign*value))/12))
                    at+=1
            self.assertEqual(at,len(encoded))
            self.assertEqual(counts[0],len(rows))

    def test_archives_order_cap_cursor(self):
        self.archive_checks(False)

    @unittest.skipUnless((WORK/"build/halfkp/scan").is_file(),"Optional legacy scanner unavailable")
    def test_legacy_archive(self):
        self.archive_checks(True)

    def archive_checks(self,old):
        entry,rows=fixture(self.root/f"{old}.7z",legacy=old)
        v=Volume(entry)
        expected=np.unpackbits(np.frombuffer(v.mask(),dtype="u1"),bitorder="little")[:len(rows)]
        self.assertEqual(sum(expected),3)
        self.assertTrue(expected[-3:].all())
        for mode in (0,1,2):
            a=list(windows(v,dict(workers=1,window=1),mode))
            b=list(windows(v,dict(workers=20,window=1),mode))
            self.assertEqual(len(a),2)
            for left,right in zip(a,b,strict=True):
                self.assertEqual(left[0],right[0])
                np.testing.assert_array_equal(left[1],right[1])
            again=list(windows(v,dict(workers=4,window=1),mode,a[0][0]))
            self.assertEqual(len(again),1)
            np.testing.assert_array_equal(a[1][1],again[0][1])
        with self.assertRaisesRegex(ValueError,"checksum mismatch"):
            Volume(dict(entry,sha256="0"*64))
        v.parts["positions_000001.csv"][2]["sha256"]="0"*64
        with self.assertRaisesRegex(ValueError,"Damaged"):
            list(v.blocks())

    def test_batch_conservation(self):
        carry=np.empty(0,DTYPE)
        actual=[]
        expected=[]
        for k,n in enumerate([1,0,3,101,2,5,14]):
            a=np.zeros(n,DTYPE)
            a["y"]=np.arange(n)+k*1000
            order=shuffle(a,42,k//3,k)
            expected.extend(a["y"][order])
            it=batches(a,order,carry,13,k==6)
            while True:
                try:
                    b=next(it)
                    actual.extend(b["y"])
                except StopIteration as e:
                    carry=e.value
                    break
        self.assertEqual(actual,expected)
        self.assertEqual(len(carry),0)

    def test_factorisation_index_and_gradient(self):
        import jax
        import jax.numpy as jnp
        # Exercise both endpoints of every king block, a repeated feature,
        # and a masked padding row. Gradients for a shared row must sum.
        ids=np.array([[hp.halfkp_index(k,0,0,0),hp.halfkp_index(k,63,4,1),
                       hp.halfkp_index(k,0,0,0),1] for k in range(64)])
        p=dict(w1=jnp.zeros((40960,2)),psqt=jnp.arange(1280,dtype=jnp.float32).reshape(640,2))
        w=fold(p)["w1"]
        np.testing.assert_array_equal(w[ids],p["psqt"][ids%640])
        mask=jnp.array([1,1,1,0])
        grad=jax.grad(lambda q:(fold(q)["w1"][ids]*mask[None,:,None]).sum())(p)
        np.testing.assert_array_equal(grad["psqt"],grad["w1"].reshape(64,640,2).sum(0))
        np.testing.assert_array_equal(grad["psqt"][[0,1,639],0],[128,0,64])

    def test_factorised_initialisation_and_reference(self):
        cfg=dict(version=1,batch=32,hidden=16,seed=1,lr=.001,weight_decay=1e-5,huber=.1)
        plain=Model(cfg)
        candidate=Model(dict(cfg,version=2,factorisation=FACTORISATION))
        for name,value in plain.params.items():
            np.testing.assert_array_equal(value,fold(candidate.params)[name])
        rows=DATA+[CHECK]
        raw=("\n".join(rows)+"\n").encode()
        _,examples,_=Encoder(1)(("test",0,len(rows),raw,bytes(len(rows))))
        self.assertEqual(set(examples["s"]),{0,1})
        i,m,s,_=candidate.inputs(examples[:32])
        np.testing.assert_array_equal(plain.predict(plain.params,i,m,s),
                                      candidate.predict(candidate.params,i,m,s))
        candidate.train(examples,np.arange(len(examples)),True)
        trained=candidate.jax.device_get(candidate.params)
        self.assertTrue(np.any(trained["psqt"]!=0))
        inputs=tuple(examples[k] for k in ("i","m","s"))
        np.testing.assert_allclose(reference(trained,*inputs),
                                   hp.predict_numpy(fold(trained),*inputs),atol=1e-6)
        self.assertIn("psqt",trained)
        self.assertNotIn("psqt",fold(trained))

    def test_a1_schema(self):
        self.assertTrue(uses_factorisation(A1))
        for change in (dict(hidden2=0),dict(hidden2=16),dict(score_pov="mover"),
                       dict(version=2),dict(hidden=256),dict(activation="screlu"),
                       dict(output_heads=4),dict(factorisation=None)):
            with self.assertRaises(ValueError):
                uses_factorisation(dict(A1,**change))
        with self.assertRaises(ValueError):
            uses_factorisation(dict(version=2,factorisation=FACTORISATION,hidden2=8))

    def test_a1_seed_gradients_checkpoint_and_pov(self):
        cfg=dict(A1,batch=32,seed=1,lr=.001,weight_decay=1e-5,huber=.1)
        e1=Model({k:cfg[k] for k in ("hidden","batch","seed","lr","weight_decay","huber",
                                      "factorisation")} | dict(version=2))
        a=Model(cfg)
        for key in ("w1","b1","psqt"):
            np.testing.assert_array_equal(a.params[key],e1.params[key])
        self.assertFalse(np.any(a.params["psqt"]))
        self.assertEqual(a.params["w2"].shape,(1024,8))
        self.assertEqual(a.params["w3"].shape,(8,))
        start=a.jax.device_get(a.params)
        raw=("\n".join(DATA)+"\n").encode()
        _,rows,_=Encoder(1)(("test",0,len(DATA),raw,bytes(len(DATA))))
        steps,n,_=a.train(rows,np.arange(len(rows)),True)
        trained=a.jax.device_get(a.params)
        for key in trained:
            self.assertTrue(np.any(start[key]!=trained[key]),key)
        i,m,s=(rows[k] for k in ("i","m","s"))
        expected=reference(trained,i,m,s)
        np.testing.assert_allclose(expected,hp.predict_numpy(fold(trained),i,m,s),atol=1e-6)
        np.testing.assert_array_equal(a.predict(a.params,i,m,s),a.predict(a.params,i,m,1-s))
        with a.jax.default_matmul_precision("highest"):
            np.testing.assert_allclose(expected,a.predict(a.params,i,m,s),atol=2e-5)
        state=dict(generation=0,step=steps,trained=n,offered=n,phase="validate")
        checksum=a.checkpoint(self.root,"a1",state)
        restored=Model(cfg)
        self.assertEqual(restored.restore(self.root,"a1"),(state,checksum))
        for x,y in zip(a.jax.tree.leaves((a.params,a.opt)),
                       a.jax.tree.leaves((restored.params,restored.opt)),strict=True):
            np.testing.assert_array_equal(x,y)
        with self.assertRaises(ValueError):
            e1.restore(self.root,"a1")
        a.export(self.root,rows)
        with (self.root/"halfkp_model.txt").open() as f:
            self.assertEqual(f.readline().strip(),"SHAKEYBOT_HALFKP_WP_2L_V1")
            self.assertEqual(f.readline().strip(),"40960 512 8")

    def test_a1_integer_limits(self):
        np.testing.assert_array_equal(rounded_cp(np.array([-1.5,-0.5,0.49,0.5,1.5])),[-2,-1,0,1,2])
        i=np.zeros((1,2,1),np.int32)
        m=np.ones_like(i)
        # Both perspectives saturate. Two products sum to exactly INT32_MIN.
        q=dict(w1_q=np.array([[32767]],np.int16),b1_q=np.array([1],np.int32),
               w2_q=np.full((2,8),-32768,np.int16),b2_q=np.full(8,2**31+2**29,np.int64),
               w3_q=np.full(8,-4096,np.int16),b3_q=0,activation_scale=32768,
               layer2_weight_scale=32768,output_weight_scale=32768,output_scale_cp=1200)
        np.testing.assert_array_equal(integer_reference(q,i,m),[-600])
        p=dict(w1=np.zeros((40960,1),np.float32),b1=np.ones(1,np.float32),
               w2=np.zeros((2,8),np.float32),b2=np.full(8,.25,np.float32),
               w3=np.full(8,.125,np.float32),b3=np.float32(-.125))
        args=(1200,i,m,np.array([1]),np.array([150]))
        result,pred,_=quantisation_check(p,*args)
        np.testing.assert_array_equal(result["b2_q"],np.full(8,2**28))
        self.assertEqual(result["b3_q"],-2**42)
        np.testing.assert_array_equal(pred,[150])
        for name in ("b1","b2","b3","w2"):
            with self.assertRaises(ValueError):
                quantisation_check(dict(p,**{name:np.full_like(p[name],1e18)}),*args)

    def test_control_guard(self):
        archive=self.root/"sample.7z"
        fixture(archive)
        with self.assertRaises(ValueError):
            uses_factorisation(dict(version=1,factorisation=FACTORISATION))
        with self.assertRaises(ValueError):
            uses_factorisation(dict(version=2,factorisation="unknown"))
        def invoke(name,*extra):
            args=["train","audit","--archive",str(archive),"--run-dir",str(self.root/name),*extra]
            with patch("sys.argv",args),contextlib.redirect_stdout(io.StringIO()):
                main()
        invoke("control")
        control=self.root/"control"
        cfg=json.loads((control/"run.json").read_text())
        self.assertEqual(cfg["version"],1)
        self.assertNotIn("factorisation",cfg)
        audit=json.loads((control/"audit-00000.json").read_text())
        totals=audit["totals"]
        args=["--factorisation",FACTORISATION,"--baseline-dir",str(control)]
        result=dict(epoch=1,run=audit["run"],totals=totals,step=1)
        save(control/"result.json",result)
        dry=["train","start","--dry-run","--run-dir",str(self.root/"dry"),"--archive",str(archive),*args]
        with patch("sys.argv",dry),contextlib.redirect_stdout(io.StringIO()) as output:
            main()
        self.assertEqual(json.loads(output.getvalue())["config"]["baseline"]["run"],audit["run"])
        self.assertFalse((self.root/"dry").exists())
        invoke("matched",*args)
        with self.assertRaisesRegex(ValueError,"Settings or archives"):
            invoke("wrong-seed",*args,"--seed","2")
        for field in ("step","totals"):
            altered=dict(result)
            altered[field]=2 if field=="step" else dict(totals,checks=-1)
            save(control/"result.json",altered)
            with self.assertRaisesRegex(ValueError,"Audit counts"):
                invoke("wrong-"+field,*args)

    def test_interrupted_validation_and_checkpoint_fallback(self):
        self.validation_recovery(False)

    def test_factorised_validation_and_checkpoint_fallback(self):
        self.validation_recovery(True)

    def validation_recovery(self,factorised):
        path=self.root/"sample.7z"
        fixture(path)
        run=self.root/"saved"
        def invoke(action):
            args=["train",action,"--run-dir",str(run)]
            if action=="start":
                args+=["--hidden-size","16","--batch-size","64","--window-chunks","1",
                       "--pause-after-windows","1","--archive",str(path)]
                if factorised:
                    args+=["--factorisation",FACTORISATION]
            with patch("sys.argv",args),contextlib.redirect_stdout(io.StringIO()):
                main()
            return json.loads((run/"status.json").read_text())
        self.assertEqual(invoke("start")["phase"],"paused")
        old=json.loads((run/"checkpoint-1.json").read_text())
        # Simulate a crash in validation. First validation window is durable.
        from . import run as coordinator
        real=coordinator.save
        def after_save(path,meta):
            real(path,meta)
            if path.name=="validation.json" and meta["volume"]==0:
                raise RuntimeError("injected validation interruption")
        def stop_during_validation(model,data,metrics):
            real_eval(model,data,metrics)
            if (run/"checkpoint-0.json").exists() and (run/"status.json").exists():
                if json.loads((run/"status.json").read_text())["phase"]=="validating":
                    (run/"pause.request").touch()
        real_eval=coordinator.Model.evaluate
        with patch.object(coordinator,"save",side_effect=after_save), \
             patch.object(coordinator.Model,"evaluate",stop_during_validation):
            with self.assertRaisesRegex(RuntimeError,"injected"):
                invoke("resume")
        val=json.loads((run/"validation.json").read_text())
        self.assertGreater(val["cursor"],0)
        # A validation-only restart must not take another optimizer step.
        with patch.object(coordinator.Model,"train",side_effect=AssertionError("retrained")):
            self.assertEqual(invoke("resume")["phase"],"complete")
        result=json.loads((run/"result.json").read_text())
        self.assertEqual(result["totals"]["validation"],sum(json.loads(
            (run/"validation.json").read_text())["counts"]))
        # Recovery from a damaged newest generation chooses the earlier one.
        cfg=json.loads((run/"run.json").read_text())
        (run/"checkpoint-0.npz").write_bytes(b"damaged")
        model=coordinator.Model(cfg)
        state,checksum=model.restore(run,result["run"])
        self.assertEqual(checksum,old["sha256"])
        self.assertEqual(state["cursor"],71)

    def test_crash_before_archive_consumption(self):
        entry,_=fixture(self.root/"bad.7z")
        v=Volume(entry)
        v.selection["sha256"]="0"*64
        with self.assertRaisesRegex(ValueError,"mask mismatch"):
            next(windows(v,dict(window=1,workers=2),1))

    def test_two_volume_gpu_resume(self):
        self.gpu_resume(False)

    def test_factorised_two_volume_gpu_resume(self):
        self.gpu_resume(True)

    def gpu_resume(self,factorised):
        paths=[self.root/f"v{i}.7z" for i in (1,2)]
        for i,path in enumerate(paths,1):
            fixture(path,i)
        def invoke(name,action,pause=0):
            root=self.root/name
            args=["train",action,"--run-dir",str(root),"--pause-after-windows",str(pause)]
            if action=="start":
                args+=["--hidden-size","16","--batch-size","64","--window-chunks","1",
                       "--archive",str(paths[0]),"--archive",str(paths[1])]
                if factorised:
                    args+=["--factorisation",FACTORISATION]
            with patch("sys.argv",args),contextlib.redirect_stdout(io.StringIO()):
                main()
            return json.loads((root/"status.json").read_text())
        self.assertEqual(invoke("full","start")["phase"],"complete")
        self.assertEqual(invoke("restart","start",2)["phase"],"paused")
        self.assertEqual(invoke("restart","resume")["phase"],"complete")
        for name in ("full","restart"):
            root=self.root/name
            run=json.loads((root/"result.json").read_text())
            self.assertEqual(run["totals"]["skipped"],6)
            self.assertEqual(run["step"],(run["totals"]["train"]+63)//64)
            self.assertEqual(sum(m["rows"] for m in run["material"].values()),run["totals"]["validation"])
            cp=next(p for p in root.glob("checkpoint-?.npz") if sha(p)==run["checkpoint"])
            cfg=json.loads((root/"run.json").read_text())
            self.assertEqual(uses_factorisation(cfg),factorised)
            with np.load(cp,allow_pickle=False) as state:
                params=checkpoint_parameters(state,cfg,run)
                if factorised:
                    self.assertTrue(np.any(params["psqt"]!=0))
                    self.assertNotIn("psqt",fold(params))
                weights={k:state[k] for k in state.files if k not in ("metadata","carry")}
                if name=="full":
                    expected=weights
                    ref_step=run["step"]
                else:
                    self.assertEqual(ref_step,run["step"])
                    self.assertEqual(set(weights),set(expected))
                    for key,leaf in expected.items():
                        np.testing.assert_allclose(leaf,weights[key],rtol=1e-5,atol=1e-6)
        self.assertEqual(invoke("restart","resume")["phase"],"complete")


if __name__=="__main__":
    unittest.main()
