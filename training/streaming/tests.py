"""Offline archive, native encoder, deterministic replay and real GPU regression tests."""
import contextlib
import hashlib
import io
import json
import subprocess
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zlib

import numpy as np
import py7zr

from training import dataset_contract as dc
from training import halfkp_train as hp
from .common import WORK,save,sha,uses_factorisation,FACTORISATION
from .source import DTYPE,Volume,Encoder,windows
from .model import Model,batches,fold,shuffle
from .verify import checkpoint_parameters,reference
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
        # The v2 control has its own v1 baseline metadata. Only the immediate
        # predecessor should be used for B1, including the held-out panel.
        e1=self.root/"matched"
        ea=json.loads((e1/"audit-00000.json").read_text())
        save(e1/"result.json",dict(result,run=ea["run"]))
        b1=["--factorisation",FACTORISATION,"--baseline-dir",str(e1),"--activation","screlu"]
        invoke("squared",*b1)
        bcfg=json.loads((self.root/"squared/run.json").read_text())
        self.assertEqual(bcfg["baseline"]["panels"],[ea["panel"]])
        with self.assertRaisesRegex(ValueError,"control"):
            invoke("wrong-control",*args,"--activation","screlu")
        with self.assertRaisesRegex(ValueError,"Settings or archives"):
            invoke("wrong-batch",*b1,"--batch-size","32")
        with self.assertRaises(ValueError):
            uses_factorisation(dict(bcfg,version=2))
        with self.assertRaises(ValueError):
            uses_factorisation(dict(bcfg,activation="unknown"))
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

    def test_screlu_validation_and_checkpoint_fallback(self):
        self.validation_recovery(True,squared=True)

    def validation_recovery(self,factorised,squared=False):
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
                if squared:
                    args+=["--activation","screlu"]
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

    def test_screlu_two_volume_gpu_resume(self):
        self.gpu_resume(True,squared=True)

    def test_screlu_forward_and_gradient(self):
        import jax
        import jax.numpy as jnp
        args=(jax,jnp,1,5,0,0,"materialized")
        p,forward=hp.build_halfkp_model(*args,activation="screlu")
        control,_=hp.build_halfkp_model(*args)
        for key,value in p.items():
            np.testing.assert_array_equal(value,control[key])
        p["b1"]=jnp.array([-.5,.25,.5,.75,1.5])
        p["w2"]=jnp.arange(1,11,dtype=jnp.float32)
        indices=jnp.zeros((2,2,1),dtype=jnp.int32)
        mask=jnp.zeros_like(indices)
        def score(bias):
            return forward(dict(p,b1=bias),indices,mask,jnp.array([0,1]))
        expected=np.dot([0,.0625,.25,.5625,1],[7,9,11,13,15])
        np.testing.assert_allclose(score(p["b1"]),[expected,expected])
        np.testing.assert_allclose(jax.grad(lambda b:score(b)[0])(p["b1"]),[0,4.5,11,19.5,0])
        with self.assertRaises(ValueError):
            hp.build_halfkp_model(jax,jnp,1,5,2,0,"materialized",activation="screlu")

    def test_screlu_kernels_and_export(self):
        p=dict(w1=np.zeros((hp.FEATURE_COUNT,1),np.float32),b1=np.array([.5],np.float32),
               w2=np.array([1.,0.],np.float32),b2=np.float32(0),output_scale_cp=1200.)
        paths=[]
        for activation,expected in (("crelu",600),("screlu",300)):
            path=self.root/activation
            hp.export_model(p,path,activation=activation)
            model=hp.load_exported_model(path)
            self.assertEqual(model["activation"],activation)
            q=hp.quantize_exported_model(model,32768,32767)
            i=np.zeros((1,2,1),np.int32)
            np.testing.assert_equal(hp.predict_quantized_cp(q,i,i,np.zeros(1)),[expected])
            paths.append(path.with_suffix(".quant"))
            hp.export_quantized_model(q,paths[-1])
        for bad in (dict(b1=[1e8]),dict(b2=1e8),dict(output_scale_cp=100.),dict(w2=[2.,0.])):
            with self.assertRaises(ValueError):
                hp.quantize_exported_model(dict(model,**bad),32768,32767)
        with self.assertRaises(ValueError):
            hp.quantize_exported_model(model,32769,32767)
        np.testing.assert_equal(hp.screlu_output_cp(np.array([-2**63,-1,0,1,2**63-1]),2400),
                                [-30000,-1,0,1,30000])
        text=paths[-1].read_text()
        for i,(before,after) in enumerate([
            ("SCRELU_QUANT_V1","SCRELU_QUANT_V2"),
            ("output_scale_cp 1200","output_scale_cp 100"),
            ("activation_scale 32768","activation_scale 32769"),
            ("output_weight_scale 32767","output_weight_scale 0"),
            ("b1_i32\n16384","b1_i32\n2147483647"),
            ("b2_i64\n0","b2_i64\n9223372036854775807"),
        ]):
            self.assertIn(before,text)
            bad_path=self.root/f"invalid-{i}.txt"
            bad_path.write_text(text.replace(before,after))
            paths.append(bad_path)
        repo=Path(__file__).resolve().parents[2]
        exe=self.root/"kernels"
        for flags in ([],["-DSHAKEYBOT_ENABLE_AVX2_DISPATCH=1"]):
            subprocess.run(["g++","-std=c++20","-O2","-Iexternal","-Iinclude",*flags,
                            "training/streaming/test_screlu.cpp","src/config.cpp","src/path_utils.cpp",
                            "-pthread","-o",exe],cwd=repo,check=True)
            subprocess.run([exe,*paths],check=True)

    def gpu_resume(self,factorised,squared=False):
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
                if squared:
                    args+=["--activation","screlu"]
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
            self.assertEqual(cfg.get("activation")=="screlu",squared)
            with (root/"halfkp_model.txt").open() as f:
                self.assertEqual(f.readline().strip(),hp.DIRECT_HEADERS[cfg.get("activation","crelu")])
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
