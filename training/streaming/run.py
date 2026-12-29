"""Coordinate deterministic CPU windows, committed GPU updates and a frozen validation pass."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import resource
import time

import numpy as np

from training import halfkp_train as hp
from .common import check, digest, save, sha
from .source import Volume, COUNTERS, LIB, windows
from .model import Model, shuffle
from . import comparison


def buffered(iterator):
    # Exactly one uncommitted CPU window may be built while JAX consumes another.
    with closing(iterator),ThreadPoolExecutor(max_workers=1) as pool:
        upcoming=pool.submit(next,iterator,None)
        while (item:=upcoming.result()) is not None:
            upcoming=pool.submit(next,iterator,None)
            yield item
            del item


def memory():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1)


def new_metrics():
    return dict(sums=[0.]*6,counts=[0]*6)


def panel_slice(rows,cfg,idx,offset):
    # Distinct deterministic seeds for quick validation, independent of training.
    size=max(1,65536//len(cfg["ledger"])//3)
    rng=np.random.Generator(np.random.PCG64([cfg["seed"],idx,offset,731]))
    return rows[rng.choice(len(rows),min(len(rows),size),replace=False)]


def preflight(root,volumes,cfg,run_id,report,stop,interval):
    samples=[]
    totals={k:0 for k in COUNTERS}
    for idx,v in enumerate(volumes):
        path=root/f"audit-{idx:05d}.json"
        a=dict(run=run_id,sha256=v.sha,offset=0,panel=[],totals={k:0 for k in COUNTERS})
        if path.exists():
            a=json.loads(path.read_text())
            check(a["run"]==run_id and a["sha256"]==v.sha,"Stale audit")
        for offset in a["panel"]:
            with closing(windows(v,cfg,2,offset)) as it:
                _,rows,_=next(it)
                samples.append(panel_slice(rows,cfg,idx,offset))
        last=time.monotonic()
        if a["offset"]<v.rows:
            report("auditing",volume=idx+1,rows=a["offset"],total=v.rows)
            with closing(windows(v,cfg,0,a["offset"])) as it:
                for end,rows,counts in it:
                    # Select up to three reproducible windows per volume.
                    which=len(a["panel"])
                    if len(rows) and which<3 and (which==0 or end>=v.rows*(which/3)):
                        a["panel"].append(a["offset"])
                        samples.append(panel_slice(rows,cfg,idx,a["offset"]))
                    for k,n in zip(COUNTERS,counts,strict=True):
                        a["totals"][k]+=int(n)
                    a["offset"]=end
                    if stop.exists() or time.monotonic()-last>=min(30,interval):
                        save(path,a)
                        report("auditing",volume=idx+1,rows=end,total=v.rows,peak_rss_mib=memory())
                        last=time.monotonic()
                        if stop.exists():
                            return None,None
        t=a["totals"]
        check(t["source"]==v.rows==a["offset"] and t["source"]==t["positive"]+t["negative"]+t["zero"]
              and t["train"]+t["validation"]==2*(v.rows-t["skipped"]+t["horizontal"]),
              "Archive audit or augmentation count failed")
        if v.selection:
            check(t["skipped"]==v.selection["skipped"],"Duplicate cap count failed")
        a["corrections"]=v.meta["corrections"]
        a["selection"]=v.selection
        save(path,a)
        report("audited",volume=idx+1,**t,peak_rss_mib=memory())
        for k,n in t.items():
            totals[k]+=n
    check(totals["train"] and samples,"Need both train and held-out positions")
    return totals,np.concatenate(samples)


def train(root,volumes,cfg,run_id,model,state,stop,args,report,panel,totals):
    last_save=last_log=time.monotonic()
    processed=0
    checksum=None
    start_trained=state["trained"]
    start=time.monotonic()
    for idx in range(state["volume"],len(volumes)):
        v=volumes[idx]
        report("training",volume=idx+1,cursor=state["cursor"],step=state["step"],device=model.device.device_kind)
        with closing(buffered(windows(v,cfg,1,state["cursor"]))) as it:
            for end,rows,_ in it:
                order=shuffle(rows,cfg["seed"],idx,state["cursor"])
                last=end==v.rows
                finish=last and idx+1==len(volumes)
                steps,n,loss=model.train(rows,order,finish)
                state["step"]+=steps
                state["loss_sum"]+=loss
                state["trained"]+=n
                state["offered"]+=len(rows)
                state["cursor"]=0 if last else end
                state["volume"]=idx+int(last)
                processed+=1
                check(state["trained"]+len(model.carry)==state["offered"],"Training row count mismatch")
                if finish:
                    check(state["trained"]==totals["train"] and not len(model.carry),"Final batch mismatch")
                    state["phase"]="validate"
                pause=stop.exists() or processed==args.pause_after_windows
                now=time.monotonic()
                if last or pause or now-last_save>=args.save_seconds:
                    checksum=model.checkpoint(root,run_id,state)
                    q=new_metrics()
                    model.evaluate(panel,q)
                    report("checkpoint",step=state["step"],trained=state["trained"],carry=len(model.carry),
                           quick_mae_cp=sum(q["sums"])/sum(q["counts"]),peak_rss_mib=memory())
                    last_save=time.monotonic()
                if pause:
                    return None
                if last or now-last_log>=15:
                    stats=model.device.memory_stats() or {}
                    rate=(state["trained"]-start_trained)/max(now-start,.001)
                    report("training",volume=idx+1,cursor=end,step=state["step"],trained=state["trained"],
                           total=totals["train"],loss=state["loss_sum"]/max(state["trained"],1),
                           rows_per_second=round(rate),
                           train_seconds_remaining=round((totals["train"]-state["trained"])/max(rate,1)),
                           peak_rss_mib=memory(),peak_jax_mib=round(stats.get("peak_bytes_in_use",0)/2**20,1))
                    last_log=now
    return checksum


def validate(root,volumes,cfg,run_id,model,checksum,report,stop,interval,totals):
    path=root/"validation.json"
    progress=dict(run=run_id,model=checksum,volume=0,cursor=0,**new_metrics())
    if model.heads:
        model.load_control(cfg)
        progress.update(comparison=comparison.empty(cfg["baseline"]["checkpoint"]),e1=new_metrics())
    if path.exists():
        saved=json.loads(path.read_text())
        if saved["run"]==run_id and saved["model"]==checksum:
            if model.heads:
                check(saved["comparison"]["checkpoint"]==cfg["baseline"]["checkpoint"],
                      "E1 validation checkpoint changed")
            progress=saved
    last=time.monotonic()
    for idx in range(progress["volume"],len(volumes)):
        v=volumes[idx]
        report("validating",volume=idx+1,cursor=progress["cursor"])
        with closing(buffered(windows(v,cfg,2,progress["cursor"]))) as it:
            for end,rows,_ in it:
                model.evaluate(rows,progress)
                progress["volume"]=idx+int(end==v.rows)
                progress["cursor"]=end if end<v.rows else 0
                if stop.exists() or end==v.rows or time.monotonic()-last>=min(interval,30):
                    save(path,progress)
                    report("validating",volume=idx+1,cursor=end,validated=sum(progress["counts"]),
                           total=totals["validation"],peak_rss_mib=memory())
                    last=time.monotonic()
                    if stop.exists():
                        return None
    check(sum(progress["counts"])==totals["validation"],"Held-out row mismatch")
    if model.heads:
        e1=progress["e1"]
        check(sum(e1["counts"])==totals["validation"] and e1["counts"]==progress["counts"],
              "E1 validation counts differ")
        mae=sum(e1["sums"])/totals["validation"]
        check(abs(mae-cfg["baseline"]["mae_cp"])<0.01,
              f"Frozen E1 MAE differs from its original result ({mae:.6f} cp)")
        report("compared",e1_mae_cp=mae,e1_seconds=round(progress["comparison"]["e1_seconds"],2))
    return progress


def execute(root,cfg,args,report,stop):
    run_id=digest([cfg,sha(LIB)])
    report("verifying",archives=len(cfg["ledger"]))
    volumes=[Volume(a) for a in cfg["ledger"]]
    check(len({v.meta["dataset_id"] for v in volumes})==len(volumes),
          "Repeated volume ID. Run overlapping pilot samples separately.")
    done=root/"result.json"
    if done.exists():
        result=json.loads(done.read_text())
        check(result["run"]==run_id and sha(root/"halfkp_model.txt")==result["export_sha256"],
              "Incompatible or damaged finished run")
        report("complete",step=result["step"],mae_cp=result["mae_cp"])
        return
    totals,panel=preflight(root,volumes,cfg,run_id,report,stop,args.save_seconds)
    if stop.exists() or totals is None:
        report("paused",stage="audit")
        return
    control=cfg.get("baseline")
    if control:
        steps=(totals["train"]+cfg["batch"]-1)//cfg["batch"]
        check(totals==control["totals"] and steps==control["step"],
              "Audit counts or expected updates differ from baseline")
        if "panels" in control:
            offsets=[json.loads((root/f"audit-{i:05d}.json").read_text())["panel"]
                     for i in range(len(volumes))]
            check(offsets==control["panels"],"Fixed validation sample differs from E1")
        report("baseline_matched",run=control["run"],expected_updates=steps)
    if args.action=="audit":
        report("ready",**totals)
        return
    model=Model(cfg)
    state,checksum=model.restore(root,run_id)
    if state is None:
        state=dict(generation=0,volume=0,cursor=0,step=0,trained=0,offered=0,loss_sum=0.,phase="train")
    if state["phase"]=="train":
        checksum=train(root,volumes,cfg,run_id,model,state,stop,args,report,panel,totals)
        if checksum is None:
            report("paused",stage=state["phase"],step=state["step"],trained=state["trained"])
            return
    check(state["phase"]=="validate" and state["trained"]==totals["train"],"Invalid frozen model")
    if control:
        check(state["step"]==control["step"],"Update count differs from baseline")
    metrics=validate(root,volumes,cfg,run_id,model,checksum,report,stop,args.save_seconds,totals)
    if metrics is None:
        report("paused",stage="validation",step=state["step"])
        return
    report("exporting",step=state["step"])
    model.export(root,panel)
    result=dict(run=run_id,step=state["step"],totals=totals,epoch=1,
                loss=state["loss_sum"]/state["trained"],checkpoint=checksum,
                mae_cp=sum(metrics["sums"])/sum(metrics["counts"]),
                material=hp.bucket_stats_from_sums(metrics["sums"],metrics["counts"]),
                export_sha256=sha(root/"halfkp_model.txt"),peak_rss_mib=memory())
    if model.heads:
        e1=metrics["e1"]
        e1_mae=sum(e1["sums"])/totals["validation"]
        result.update(trained_per_head=dict(zip(comparison.HEADS,model.trained_per_head.tolist(),strict=True)),
                      e1_mae_cp=e1_mae,e1_material=hp.bucket_stats_from_sums(e1["sums"],e1["counts"]),
                      comparison=comparison.summary(metrics["comparison"],totals["validation"],
                                                    result["mae_cp"],e1_mae))
    save(done,result)
    report("complete",step=state["step"],trained=state["trained"],mae_cp=result["mae_cp"],
           model=str(root/"halfkp_model.txt"),peak_rss_mib=memory())
