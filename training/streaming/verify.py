"""Check exported HalfKP predictions against the C++ engine on a small sample."""
from pathlib import Path
import argparse
import json
import subprocess
import tempfile
import numpy as np
from training import halfkp_train as hp
from .common import DEFAULT_RUN,WORK,check,sha,uses_factorisation
from .model import fold
from .source import Volume


def checkpoint_parameters(data,cfg,summary):
    meta=json.loads(str(data["metadata"]))
    check(meta["run"]==summary["run"] and meta["step"]==summary["step"] and
          meta["phase"]=="validate","Wrong checkpoint for this export")
    h=cfg["hidden"]
    shapes={"b1":(h,), "b2":(), "w1":(hp.FEATURE_COUNT,h), "w2":(2*h,)}
    named=uses_factorisation(cfg)
    if named:
        shapes["psqt"]=(640,h)
    params={}
    for i,(name,shape) in enumerate(shapes.items()):
        # v1 flattened the four parameters alphabetically, before Adam state.
        value=data[name if named else f"arr_{i}"]
        check(value.shape==shape and value.dtype==np.float32 and np.isfinite(value).all(),
              f"Invalid checkpoint parameter {name}")
        params[name]=value
    return params


def reference(params,indices,mask,stm,diagnostics=None,*,activation="crelu"):
    if "psqt" not in params:
        return hp.predict_numpy(params,indices,mask,stm)
    # Independently combine the raw feature rows for this batch. The engine
    # gets the ordinary folded export, never the shared parameters.
    active=params["w1"][indices]
    active+=params["psqt"][indices % 640]
    hidden=(active*mask[...,None]).sum(axis=2)+params["b1"]
    if diagnostics is not None:
        diagnostics.update(inactive_fraction=float(np.mean(hidden<=0)),
                           saturated_fraction=float(np.mean(hidden>=1)))
    clipped=np.clip(hp.order_perspectives(hidden,stm),0,1)
    if activation=="screlu":
        clipped*=clipped
    return clipped @ params["w2"]+params["b2"]


def quantisation_check(params,scale,indices,mask,stm,expected,activation):
    """Compute default int16 weights once from the verified frozen checkpoint."""
    effective=fold(params)
    effective["output_scale_cp"]=scale
    effective["activation"]=activation
    qa=hp.auto_i16_scale(effective["w1"],32768)
    qw=hp.auto_i16_scale(effective["w2"],32768)
    q=hp.quantize_exported_model(effective,qa,qw)
    predictions=hp.predict_quantized_cp(q,indices,mask,stm)
    gap=np.abs(predictions-np.rint(expected))
    return q,predictions,dict(max_abs_weight=float(np.abs(effective["w1"]).max()),
                activation_scale=qa,output_weight_scale=qw,
                quant_mae_cp=float(gap.mean()),quant_max_gap_cp=float(gap.max()))


def engine_scores(path,fens,stm,*,quant=False):
    args=[WORK/"build/halfkp/check_engine",path]
    if quant:
        args.append("--quant")
    raw=subprocess.check_output(args,input="\n".join(fens)+"\n",text=True)
    result=np.array([list(map(int,line.split())) for line in raw.splitlines()])
    check(result.shape==(len(fens),3),"Incomplete engine evaluation")
    check(np.all(result[:,1]-result[:,2]==np.where(stm,result[:,0],-result[:,0])),
          "White POV conversion error")
    return result[:,0]


def verify(root,quantize_to=None):
    cfg=json.loads((root/"run.json").read_text())
    factorised=uses_factorisation(cfg)
    activation=cfg.get("activation","crelu")
    if quantize_to is not None:
        check(activation=="screlu","--quantize-to expects a completed B1 run")
        check(not quantize_to.exists(),"Choose a new quantised file. Existing models are preserved.")
    summary=json.loads((root/"result.json").read_text())
    path=root/"halfkp_model.txt"
    check(sha(path)==summary["export_sha256"],"Modified export")
    with path.open() as f:
        check(f.readline().strip()==hp.DIRECT_HEADERS[activation],"Run and export activation differ")
    frozen=next(p for p in root.glob("checkpoint-?.npz") if sha(p)==summary["checkpoint"])
    with np.load(frozen,allow_pickle=False) as data:
        params=checkpoint_parameters(data,cfg,summary)
    volume=Volume(cfg["ledger"][0])
    name=next(iter(volume.parts))
    chunk=volume.group([name])[0][3]
    fens=[line.split(b",")[0].decode() for line in bytes(chunk[:65536]).splitlines()[:-1][:512]]
    # Exclude KPK, handled by the engine's exact endgame probe before inference.
    fens=[f for f in fens if sum(c.isalpha() for c in f.split()[0])>3]
    check(fens,"No ordinary positions for export parity")
    i,m,s=map(np.array,zip(*(hp.encode_fen_halfkp(f) for f in fens)))
    diagnostics={}
    expected=reference(params,i,m,s,diagnostics,activation=activation)*cfg["clip_cp"]
    difference=np.abs(engine_scores(path,fens,s)-np.rint(expected))
    check(difference.max()<=1,"Engine and training scores differ by more than 1 cp")
    if factorised:
        q,predictions,metrics=quantisation_check(params,cfg["clip_cp"],i,m,s,expected,activation)
        diagnostics.update(metrics)
        if quantize_to is not None:
            quantize_to.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(dir=quantize_to.parent) as tmp:
                output=Path(tmp)/"quant.txt"
                hp.export_quantized_model(q,output)
                actual=engine_scores(output,fens,s,quant=True)
                np.testing.assert_array_equal(actual,predictions)
                diagnostics.update(quant_path=str(quantize_to),quant_sha256=sha(output),
                                   quant_engine_parity="pass")
                # Publish only a checked file. An existing destination cannot be replaced.
                quantize_to.hardlink_to(output)
    print(json.dumps(dict(positions=len(fens),max_gap_cp=float(difference.max()),
                          activation=activation,
                          white_to_move=int(s.sum()),black_to_move=int(len(s)-s.sum()),
                          side_and_tempo="pass",**diagnostics)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,default=DEFAULT_RUN)
    p.add_argument("--quantize-to",type=Path,help="Write a verified B1 model to a new path")
    args=p.parse_args()
    verify(args.run_dir,args.quantize_to)
