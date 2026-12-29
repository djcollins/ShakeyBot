"""Check exported HalfKP predictions against the C++ engine on a small sample."""
from pathlib import Path
import argparse
import json
import subprocess
import numpy as np
from training import halfkp_train as hp
from .common import DEFAULT_RUN,WORK,check,sha
from .source import Volume


def verify(root):
    cfg=json.loads((root/"run.json").read_text())
    summary=json.loads((root/"result.json").read_text())
    path=root/"halfkp_model.txt"
    check(sha(path)==summary["export_sha256"],"Modified export")
    frozen=next(p for p in root.glob("checkpoint-?.npz") if sha(p)==summary["checkpoint"])
    # JAX flattens the parameter dictionary by sorted keys before the optimizer.
    with np.load(frozen,allow_pickle=False) as data:
        params={k:data[f"arr_{i}"] for i,k in enumerate(("b1","b2","w1","w2"))}
    volume=Volume(cfg["ledger"][0])
    name=next(iter(volume.parts))
    chunk=volume.group([name])[0][3]
    fens=[line.split(b",")[0].decode() for line in bytes(chunk[:65536]).splitlines()[:-1][:512]]
    # Exclude KPK, handled by the engine's exact endgame probe before inference.
    fens=[f for f in fens if sum(c.isalpha() for c in f.split()[0])>3]
    check(fens,"No ordinary positions for export parity")
    i,m,s=map(np.array,zip(*(hp.encode_fen_halfkp(f) for f in fens)))
    expected=hp.predict_numpy(params,i,m,s)*cfg["clip_cp"]
    raw=subprocess.check_output([WORK/"build/halfkp/check_engine",path],
                                input="\n".join(fens)+"\n",text=True)
    result=np.array([list(map(int,line.split())) for line in raw.splitlines()])
    check(result.shape==(len(fens),3),"Incomplete engine evaluation")
    check(np.all(result[:,1]-result[:,2]==np.where(s,result[:,0],-result[:,0])),
          "White POV conversion error")
    difference=np.abs(result[:,0]-np.rint(expected))
    check(difference.max()<=1,"Engine and training scores differ by more than 1 cp")
    print(json.dumps(dict(positions=len(fens),max_gap_cp=float(difference.max()),
                          white_to_move=int(s.sum()),black_to_move=int(len(s)-s.sum()),
                          side_and_tempo="pass")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,default=DEFAULT_RUN)
    verify(p.parse_args().run_dir)
