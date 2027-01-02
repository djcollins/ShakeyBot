"""Check exported HalfKP predictions against the C++ engine on a small sample."""
from pathlib import Path
import argparse
import json
import subprocess
import tempfile
import numpy as np
from training import halfkp_train as hp
from .common import DEFAULT_RUN,WORK,check,digest,sha,uses_factorisation
from .model import fold
from .source import LIB,Volume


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
    if cfg["version"]==6:
        d=cfg["hidden2"]
        shapes.update(w2=(2*h,d),b2=(d,),w3=(d,),b3=())
    check(not any(k in data.files for k in ("w3","b3","w4","b4") if k not in shapes),
          "Unexpected checkpoint layer")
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
    clipped=np.clip(hidden,0,1).reshape(len(indices),-1)
    scores=clipped @ params["w2"]+params["b2"]
    if "w3" in params:
        if diagnostics is not None:
            diagnostics.update(hidden2_inactive=np.mean(scores<=0,axis=0).tolist(),
                               hidden2_saturated=np.mean(scores>=1,axis=0).tolist())
        scores=np.clip(scores,0,1) @ params["w3"]+params["b3"]
    return scores


def rounded_cp(cp):
    # Match std::llround, including negative ties.
    return np.copysign(np.floor(np.abs(cp)+0.5),cp)


def integer_reference(q,indices,mask):
    """White-first integer path, widening before each sum and clipping after bias."""
    qa=q["activation_scale"]
    h=(q["w1_q"][indices]*mask[...,None].astype(np.int64)).sum(axis=2)+q["b1_q"]
    h=np.clip(h,0,qa).reshape(len(indices),-1)
    second=h @ q["w2_q"]+q["b2_q"]
    if "w3_q" in q:
        qa*=q["layer2_weight_scale"]
        second=np.clip(second,0,qa) @ q["w3_q"]+q["b3_q"]
    cp=second.astype(np.longdouble)*q["output_scale_cp"]/(qa*q["output_weight_scale"])
    return rounded_cp(cp).astype(np.int64)


def quantisation_check(params,scale,indices,mask,stm,expected):
    effective=dict(fold(params),output_scale_cp=scale)
    deep="w3" in params
    def weight_scale(name):
        weights=effective[name]
        check(np.max(np.abs(weights))<=32767,f"Unrepresentable int16 weights in {name}")
        return hp.auto_i16_scale(weights,32768)
    qa=weight_scale("w1")
    q2=weight_scale("w2") if deep else None
    qw=weight_scale("w3" if deep else "w2")
    # Bound the entire sum for any legal feature set, before narrowing biases.
    def guard(name,factor,terms,bits):
        peak=float(np.max(np.abs(params[name])))*factor
        check(peak+terms*32768 < 2**(bits-1)-1, f"Insufficient headroom for {name}")
    guard("b1",qa,30,32)
    guard("b2",qa*(q2 or qw),len(params["w2"])*qa,64)
    if deep:
        guard("b3",qa*q2*qw,len(params["w3"])*qa*q2,64)
    q=hp.quantize_exported_model(effective,qa,qw,q2)
    predictions=integer_reference(q,indices,mask)
    gap=np.abs(predictions-rounded_cp(expected.astype(np.float64)))
    metrics=dict(max_abs_weight=float(np.abs(effective["w1"]).max()),
                 activation_scale=qa,output_weight_scale=qw,
                 quant_mae_cp=float(gap.mean()),quant_max_gap_cp=float(gap.max()))
    if deep:
        metrics.update(layer2_weight_scale=q2)
    return q,predictions,metrics


def engine_scores(path,fens,stm,*,quant=False,tempo=None):
    args=[WORK/"build/halfkp/check_engine",path]
    if quant:
        args.append("--quant")
    raw=subprocess.check_output(args,input="\n".join(fens)+"\n",text=True)
    result=np.array([list(map(int,line.split())) for line in raw.splitlines()])
    check(result.shape==(len(fens),3),"Incomplete engine evaluation")
    check(np.all(result[:,1]-result[:,2]==np.where(stm,result[:,0],-result[:,0])),
          "White POV conversion error")
    if tempo is not None:
        np.testing.assert_array_equal(result[:,2],tempo)
    return result[:,0]


def validation_fens(volume):
    """Fixed bounded sample of original held-out boards. No inferred FEN state."""
    import chess
    from contextlib import closing
    samples=[[],[]]
    with closing(volume.chunks(0)) as chunks:
        for _,_,end,chunk,skip in chunks:
            for line,ignored in zip(chunk.splitlines(),skip,strict=True):
                if ignored:
                    continue
                fen,value=line.decode().rsplit(",",1)
                turn=int(fen.split()[1]=="w")
                if len(samples[turn])>=256 or not hp.is_validation_position(fen,50,True):
                    continue
                board=chess.Board(fen)
                if len(board.piece_map())<=3 or not board.is_valid() or not any(board.legal_moves):
                    continue
                phase=sum(board.pieces_mask(pt,c).bit_count()*weight for c in chess.COLORS
                          for pt,weight in ((2,1),(3,1),(4,2),(5,4)))
                remaining=(max(0,24-phase)*256+12)//24
                tempo=(6*(256-remaining)+128)//256
                samples[turn].append((fen,round(100*float(value)),tempo))
            if min(map(len,samples))>=256 or end>=100000:
                break
    check(all(samples),"Missing held-out positions for one turn")
    fens,labels,bonus=zip(*(samples[0]+samples[1]))
    return fens,np.clip(labels,-1200,1200),np.array(bonus)


def verify(root,quantize_to=None):
    cfg=json.loads((root/"run.json").read_text())
    factorised=uses_factorisation(cfg)
    deep=cfg["version"]==6
    if quantize_to is not None:
        check(deep,"--quantize-to expects a completed A1 run")
        check(not quantize_to.exists(),"Choose a new quantised file. Existing models are preserved.")
    summary=json.loads((root/"result.json").read_text())
    if deep:
        check(summary["run"]==digest([cfg,sha(LIB)]) and summary["epoch"]==1 and
              summary["comparison"]["checkpoint"]==cfg["baseline"]["checkpoint"],
              "A1 configuration, control or encoder changed")
    path=root/"halfkp_model.txt"
    check(sha(path)==summary["export_sha256"],"Modified export")
    with path.open() as f:
        check(f.readline().strip()==("SHAKEYBOT_HALFKP_WP_2L_V1" if deep else "SHAKEYBOT_HALFKP_WP_V1"),
              "Run and export architecture differ")
    frozen=frozen_path(root,summary)
    with np.load(frozen,allow_pickle=False) as data:
        params=checkpoint_parameters(data,cfg,summary)
    volume=Volume(cfg["ledger"][0])
    tempo=None
    if deep:
        fens,labels,tempo=validation_fens(volume)
    else:
        name=next(iter(volume.parts))
        chunk=volume.group([name])[0][3]
        fens=[line.split(b",")[0].decode() for line in bytes(chunk[:65536]).splitlines()[:-1][:512]]
        fens=[f for f in fens if sum(c.isalpha() for c in f.split()[0])>3]
    i,m,s=map(np.array,zip(*(hp.encode_fen_halfkp(f) for f in fens)))
    diagnostics={}
    expected=reference(params,i,m,s,diagnostics)*cfg["clip_cp"]
    if deep:
        folded=hp.predict_numpy(fold(params),i,m,s)*cfg["clip_cp"]
        np.testing.assert_allclose(folded,expected,atol=0.01,rtol=1e-5)
        diagnostics.update(hidden2=cfg["hidden2"],sample_mae_cp=float(np.mean(abs(expected-labels))))
    difference=np.abs(engine_scores(path,fens,s,tempo=tempo)-rounded_cp(expected.astype(np.float64)))
    check(difference.max()<=1,"Engine and training scores differ by more than 1 cp")
    if factorised:
        q,predictions,metrics=quantisation_check(params,cfg["clip_cp"],i,m,s,expected)
        diagnostics.update(metrics)
        if quantize_to is not None:
            check(metrics["quant_max_gap_cp"]<=2 and metrics["quant_mae_cp"]<=0.5,
                  "Float-to-int16 difference exceeds limits")
            quantize_to.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(dir=quantize_to.parent) as tmp:
                output=Path(tmp)/"quant.txt"
                hp.export_quantized_model(q,output)
                actual=engine_scores(output,fens,s,quant=True,tempo=tempo)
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
    p.add_argument("--quantize-to",type=Path,help="Write a verified A1 model to a new path")
    args=p.parse_args()
    verify(args.run_dir,args.quantize_to)
