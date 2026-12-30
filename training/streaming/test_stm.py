"""F1 golden scores, gradients, formats and real eager/lazy engine checks."""
from pathlib import Path
import subprocess
import tempfile
import unittest

import chess
import numpy as np

from training import halfkp_train as hp
from .common import F1, WORK, uses_factorisation
from .model import Model, turn_score
from .verify import reference
from .source import DTYPE


def positions():
    board = chess.Board()
    board.castling_rights = 0
    # Remove all back rank pieces before pawns, keeping the kings shielded.
    yield board.copy(), "null"
    for file in "ahcbfgd":
        for rank in "18":
            board.remove_piece_at(chess.parse_square(file+rank))
            yield board.copy(), "null"
    for file in "abcdef":
        for rank in "27":
            board.remove_piece_at(chess.parse_square(file+rank))
            yield board.copy(), "null"
    for fen, move in (
        ("4k3/ppp5/8/3p4/4P3/8/PP6/4K3 w - - 0 1", "e4d5"),
        ("4k3/ppp1pppp/8/3p4/4P3/8/PPP2PPP/4K3 w - - 0 1", "e4d5"),
        ("rn2k1nr/ppp1pppp/8/3p4/4P3/8/PPP2PPP/RN2K1NR w - - 0 1", "e4d5"),
        ("4k3/ppp5/8/3pP3/8/8/PP6/4K3 w - d6 0 2", "e5d6"),
        ("1r2k3/P3pp2/8/8/8/8/5PPP/4K3 w - - 0 1", "a7b8q"),
        ("1r2k3/P3pp2/8/8/8/8/5PPP/4K3 w - - 0 1", "a7a8n"),
        ("4k3/ppp5/8/8/8/8/PP1p3P/4K3 w - - 0 1", "e1d2"),
        ("4k3/ppp5/8/8/8/8/PPP5/4K2R w K - 0 1", "e1g1"),
        ("4k3/ppp5/8/8/8/8/PPP5/R3K3 w Q - 0 1", "e1c1"),
        ("4k3/ppp5/8/8/8/8/PPP1r3/4K3 w - - 0 1", "e1e2"),
    ):
        yield chess.Board(fen), move



def golden(board):
    # One active neuron. Exactly representable fractions, unequal role
    # weights and a nonzero bias expose slot mistakes and sign mistakes.
    i,m,_=hp.encode_fen_halfkp(board.fen())
    h=[256+sum(int(x)%17-8 for x in ids[mask.astype(bool)]) for ids,mask in zip(i,m)]
    a,b=h if board.turn else h[::-1]
    numerator=(4*a-b+256)*1200
    raw=(numerator+4096)//8192
    phase=sum(len(board.pieces(pt,c))*weight for c in chess.COLORS
              for pt,weight in ((2,1),(3,1),(4,2),(5,4)))
    tempo=(6*(256-(max(0,24-phase)*256+12)//24)+128)//256
    return raw,phase,tempo


def cases():
    for board,uci in positions():
        move=chess.Move.null() if uci=="null" else board.parse_uci(uci)
        after=board.copy()
        after.push(move)
        assert board.is_valid() and after.is_valid(),board
        for flip in (False,True):
            b=board.mirror() if flip else board
            a=after.mirror() if flip else after
            u=uci
            if flip and move:
                u=chess.Move(move.from_square^56,move.to_square^56,move.promotion).uci()
            raw,phase,tempo=golden(b)
            other,_,next_tempo=golden(a)
            yield f"{raw} {other} {phase} {tempo} {next_tempo} {u} {b.fen()}\n"


def write_model(path,quant,wp=False):
    header=hp.STM_QUANT_HEADER if quant else hp.STM_HEADER
    with path.open("w") as f:
        print(header.replace("_STM_","_WP_") if wp else header,file=f)
        print("40960 512\noutput_scale_cp 1200",file=f)
        if quant:
            print("activation_scale 1024\noutput_weight_scale 8",file=f)
        print("w1_i16" if quant else "w1",file=f)
        zeros=" 0"*511
        for j in range(40960):
            print(j%17-8 if quant else (j%17-8)/1024,zeros,sep="",file=f)
        print("b1_i32" if quant else "b1",file=f)
        print(256 if quant else .25,zeros,sep="",file=f)
        print("w2_i16" if quant else "w2",file=f)
        print(4 if quant else .5,zeros," -1" if quant else " -0.125",zeros,sep="",file=f)
        print("b2_i64\n256" if quant else "b2\n0.03125",file=f)


class STM(unittest.TestCase):
    def test_contract(self):
        for bad in (dict(F1,version=2),dict(F1,hidden=256),dict(F1,score_pov="white"),
                    dict(F1,model="halfkp_wp"),dict(F1,activation="screlu"),dict(F1,output_heads=4)):
            with self.assertRaises(ValueError):
                uses_factorisation(bad)
        for deep in (False,True):
            with self.assertRaises(ValueError):
                hp.check_stm_head(512 if deep else 128,deep,1200)
        with self.assertRaises(ValueError):
            hp.order_perspectives(np.zeros((1,2,512)),np.array([-1]),True)
        self.assertTrue(uses_factorisation(F1))

    def test_gradient_and_white_boundary(self):
        import jax
        import jax.numpy as jnp
        board=chess.Board()
        board.push_uci("e2e4")
        opposite=board.copy()
        opposite.turn=True
        opposite.ep_square=None
        boards=[board,board.mirror(),opposite,opposite.mirror()]
        rows=np.zeros(4,DTYPE)
        for r,b in zip(rows,boards):
            r["i"],r["m"],r["s"]=hp.encode_fen_halfkp(b.fen())
        rows["y"]=[.2,-.2,.3,-.3]
        cfg=dict(F1,batch=4,seed=1,lr=.001,weight_decay=1e-5,huber=.1)
        model=Model(cfg)
        i,m,s,y=model.inputs(rows)
        np.testing.assert_allclose(turn_score(y,s,jnp),[-.2,-.2,.3,.3])
        p=jax.device_get(model.params)
        # Test the raw forward with a fixed bias and independent NumPy oracle.
        p["b2"]=np.array(.125,dtype=np.float32)
        _,forward=hp.build_halfkp_model(jax,jnp,1,512,0,0,"materialized",stm_first=True)
        from .model import fold
        plain=fold(p)
        raw=forward(plain,i,m,s)
        white=model.predict(p,i,m,s)
        expected=reference(p,np.asarray(i),np.asarray(m),np.asarray(s),stm_first=True)
        np.testing.assert_allclose(white,expected,atol=3e-4)
        np.testing.assert_allclose(white,hp.predict_numpy(dict(plain,stm_first=True),
                                   np.asarray(i),np.asarray(m),np.asarray(s)),atol=3e-4)
        np.testing.assert_allclose(white,np.array([-1,1,1,-1])*np.asarray(raw),atol=3e-4)
        np.testing.assert_allclose(raw[::2],raw[1::2],atol=1e-6)
        self.assertNotAlmostEqual(float(white[0]),float(white[2]),places=3)
        grad=jax.grad(lambda w:forward(dict(plain,w2=w),i,m,s).sum())(plain["w2"])
        hidden=np.clip((plain["w1"][rows["i"]]*rows["m"][...,None]).sum(2)+plain["b1"],0,1)
        expected_grad=sum(h[::1 if side else -1].reshape(-1) for h,side in zip(hidden,rows["s"]))
        np.testing.assert_allclose(grad,expected_grad,atol=1e-5)
        # Either sign bug in the actual loss would reverse this bias update.
        for side in (0,1):
            model=Model(cfg)
            rows["s"]=side
            rows["y"]=1
            model.train(rows,np.arange(4),True)
            self.assertEqual(int(np.sign(model.params["b2"])),1 if side else -1)

    def test_rounded_quant(self):
        q=dict(stm_first=True,w1_q=np.zeros((1,1)),b1_q=[0],w2_q=[0,0],
               activation_scale=100,output_weight_scale=24,output_scale_cp=1200)
        i=np.zeros((2,2,1),int)
        for b,target in ((1,1),(-1,-1),(2**60,30000),(-2**60,-30000)):
            scores=hp.predict_quantized_cp(dict(q,b2_q=b),i,i,np.array([1,0]))
            np.testing.assert_array_equal(scores,[target,-target])

    def test_legacy_loaders(self):
        # WP must evaluate identical placements identically for both turns.
        with tempfile.TemporaryDirectory(dir=WORK/"scratch") as tmp:
            root=Path(tmp)
            binary=root/"check"
            subprocess.run(["g++","-std=c++20","-O2","-Iexternal","-Iinclude","-pthread",
                            "training/streaming/check_engine.cpp","src/evaluation.cpp","src/config.cpp",
                            "src/path_utils.cpp","-o",binary],check=True)
            fens=[f"4k3/ppp5/8/3p4/4P3/8/PP6/4K3 {c} - - 0 1" for c in "wb"]
            i,m,s=map(np.array,zip(*(hp.encode_fen_halfkp(fen) for fen in fens)))
            rng=np.random.default_rng(1)
            def weights(*shape):
                return rng.integers(-16,17,shape).astype(np.float32)/128
            for depth in (1,2,3):
                p=dict(w1=weights(40960,8),b1=weights(8))
                width=16
                for layer in range(2,depth+2):
                    output=layer==depth+1
                    p[f"w{layer}"]=weights(width) if output else weights(width,8)
                    p[f"b{layer}"]=weights() if output else weights(8)
                    width=8
                fp=root/"fp"
                hp.export_model(p,fp,1200.)
                loaded=hp.load_exported_model(fp)
                quant=hp.quantize_exported_model(loaded,128,128,128,128)
                hp.export_quantized_model(quant,root/"q")
                for args,expected in (([fp],1200*hp.predict_numpy(loaded,i,m,s)),
                                      ([root/"q","--quant"],hp.predict_quantized_cp(quant,i,m,s))):
                    lines=subprocess.check_output([binary,*args],input="\n".join(fens)+"\n",text=True)
                    out=np.array([list(map(int,line.split())) for line in lines.splitlines()])
                    self.assertEqual(out[0,0],out[1,0])
                    np.testing.assert_array_equal(out[:,1]-out[:,2],out[:,0]*[1,-1])
                    np.testing.assert_allclose(out[:,0],expected,atol=1,rtol=0)

    def test_compiled(self):
        with tempfile.TemporaryDirectory(dir=WORK/"scratch") as tmp:
            root=Path(tmp)
            models=[root/name for name in ("float","quant","wp")]
            for idx,path in enumerate(models):
                write_model(path,idx!=0,idx==2)
            invalid=[]
            for content in ("SHAKEYBOT_HALFKP_STM_2L_QUANT_V1\n",hp.STM_QUANT_HEADER+"\n40960 511\n",
                            hp.STM_QUANT_HEADER+"\n40960 512\noutput_scale_cp 1200\nactivation_scale 0\n",
                            hp.STM_HEADER+"\n40960 512\noutput_scale_cp 100\n"):
                file=root/f"bad{len(invalid)}"
                file.write_text(content)
                invalid.append(file)
            data="".join(cases())
            for mode,flags in (("scalar",[]),("dispatch",["-DSHAKEYBOT_ENABLE_AVX2_DISPATCH=1",
                                                        "-DSHAKEYBOT_ENABLE_AVX512_DISPATCH=1"])):
                binary=root/mode
                subprocess.run(["g++","-std=c++20","-O2","-Iexternal","-Iinclude","-pthread",*flags,
                                "training/streaming/test_stm.cpp","training/streaming/test_stm_kernels.cpp",
                                "src/config.cpp","src/path_utils.cpp","src/tablebase.cpp",
                                "src/transposition.cpp","src/fathom_tbprobe.cpp","-o",binary],check=True)
                subprocess.run([binary,*models,*invalid],input=data,text=True,check=True)


if __name__=="__main__":
    unittest.main()
