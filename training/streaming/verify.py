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


def frozen_path(root,summary):
    for ref in root.glob("checkpoint-[01].json"):
        path=ref.with_suffix(".npz")
        if json.loads(ref.read_text())["sha256"]==summary["checkpoint"] and path.is_file():
            check(sha(path)==summary["checkpoint"],"Damaged frozen checkpoint")
            return path
    raise ValueError("Missing frozen checkpoint for this run")


def checkpoint_parameters(data,cfg,summary):
    meta=json.loads(str(data["metadata"]))
    check(meta["run"]==summary["run"] and meta["step"]==summary["step"] and
          meta["phase"]=="validate","Wrong checkpoint for this export")
    h=cfg["hidden"]
    shapes={"b1":(h,), "b2":(), "w1":(hp.FEATURE_COUNT,h), "w2":(2*h,)}
    named=uses_factorisation(cfg)
    if named:
        shapes["psqt"]=(640,h)
    if cfg["version"]==4:
        shapes.update(w2=(hp.HEAD_COUNT,2*h),b2=(hp.HEAD_COUNT,))
        check(meta.get("head_mapping")==hp.HEAD_MAPPING,"Checkpoint mapping mismatch")
    params={}
    for i,(name,shape) in enumerate(shapes.items()):
        # v1 flattened the four parameters alphabetically, before Adam state.
        value=data[name if named else f"arr_{i}"]
        check(value.shape==shape and value.dtype==np.float32 and np.isfinite(value).all(),
              f"Invalid checkpoint parameter {name}")
        params[name]=value
    return params


def reference(params,indices,mask,stm,diagnostics=None):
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
    if params["b2"].ndim:
        # Independent threshold implementation for the unfolded checkpoint.
        counts=2+np.count_nonzero(mask[:,1],axis=1)
        heads=np.searchsorted([8,16,24,32],counts)
        return (clipped*params["w2"][heads]).sum(axis=1)+params["b2"][heads]
    return clipped @ params["w2"]+params["b2"]


def quantisation_check(params,scale,indices,mask,stm,expected):
    """Compute default int16 weights once from the verified frozen checkpoint."""
    effective=fold(params)
    effective["output_scale_cp"]=scale
    qa=hp.auto_i16_scale(effective["w1"],32768)
    qw=hp.auto_i16_scale(effective["w2"],32768)
    q=hp.quantize_exported_model(effective,qa,qw)
    predictions=hp.predict_quantized_cp(q,indices,mask,stm)
    gap=np.abs(predictions-np.rint(expected))
    metrics=dict(max_abs_weight=float(np.abs(effective["w1"]).max()),
                activation_scale=qa,output_weight_scale=qw,
                quant_mae_cp=float(gap.mean()),quant_max_gap_cp=float(gap.max()))
    if effective["w2"].ndim==2:
        ids=hp.material_head_indices(mask)
        metrics["quant_mae_by_head_cp"]=[float(gap[ids==h].mean()) for h in range(hp.HEAD_COUNT)]
    return q,predictions,metrics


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


def boundary_fens():
    import chess
    # Start position with paired pieces removed, rooks and bishops before pawns.
    for count in (8,9,16,17,24,25):
        board=chess.Board()
        board.castling_rights=0
        for pair in ("a1","h1","c1","f1","b1","g1","d1","a2","h2","b2","g2","c2"):
            white=chess.parse_square(pair)
            for square in (white,chess.square_mirror(white)):
                if len(board.piece_map())>count:
                    board.remove_piece_at(square)
        for turn in (chess.WHITE,chess.BLACK):
            board.turn=turn
            check(board.is_valid(),"Invalid boundary sample")
            yield board.fen()


def verification_fens(chunk,heads):
    # Preserve the legacy sample. For C1, draw up to 128 ordinary boards per
    # head from a bounded prefix. Dedicated boundary probes cover sparse heads.
    size=2**21 if heads else 65536
    lines=bytes(chunk[:size]).splitlines()[:-1]
    if not heads:
        lines=lines[:512]
    samples=[[] for _ in range(hp.HEAD_COUNT)]
    for line in lines:
        fen=line.split(b",",1)[0].decode()
        count=sum(c.isalpha() for c in fen.split()[0])
        if count<=3:  # Avoid the exact KPK probe before network evaluation.
            continue
        head=(count-1)//8 if heads else 0
        if not heads or len(samples[head])<128:
            samples[head].append(fen)
        if heads and all(len(group)==128 for group in samples):
            break
    fens=[fen for group in samples for fen in group]
    check(fens,"No ordinary positions for export parity")
    if heads:
        fens.extend(boundary_fens())
    return fens


def verify(root,quantize_to=None):
    cfg=json.loads((root/"run.json").read_text())
    factorised=uses_factorisation(cfg)
    heads=cfg["version"]==4
    if quantize_to is not None:
        check(heads,"--quantize-to expects a completed C1 run")
        check(not quantize_to.exists(),"Choose a new quantised file. Existing models are preserved.")
    summary=json.loads((root/"result.json").read_text())
    path=root/"halfkp_model.txt"
    check(sha(path)==summary["export_sha256"],"Modified export")
    with path.open() as f:
        check(f.readline().strip()==(hp.HEAD_HEADER if heads else "SHAKEYBOT_HALFKP_WP_V1"),
              "Run and export architecture differ")
    frozen=frozen_path(root,summary)
    with np.load(frozen,allow_pickle=False) as data:
        params=checkpoint_parameters(data,cfg,summary)
    volume=Volume(cfg["ledger"][0])
    name=next(iter(volume.parts))
    chunk=volume.group([name])[0][3]
    fens=verification_fens(chunk,heads)
    i,m,s=map(np.array,zip(*(hp.encode_fen_halfkp(f) for f in fens)))
    diagnostics={}
    if heads:
        counts=np.bincount(hp.material_head_indices(m),minlength=hp.HEAD_COUNT)
        check(counts.min()>0,"Incomplete material head coverage")
        diagnostics["head_samples"]=counts.tolist()
    expected=reference(params,i,m,s,diagnostics)*cfg["clip_cp"]
    difference=np.abs(engine_scores(path,fens,s)-np.rint(expected))
    check(difference.max()<=1,"Engine and training scores differ by more than 1 cp")
    if factorised:
        q,predictions,metrics=quantisation_check(params,cfg["clip_cp"],i,m,s,expected)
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
                          activation="crelu",output_heads=cfg.get("output_heads",1),
                          white_to_move=int(s.sum()),black_to_move=int(len(s)-s.sum()),
                          side_and_tempo="pass",**diagnostics)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,default=DEFAULT_RUN)
    p.add_argument("--quantize-to",type=Path,help="Write a verified C1 model to a new path")
    args=p.parse_args()
    verify(args.run_dir,args.quantize_to)
