"""Control the local one-epoch GPU trainer. Never generate labels in this process."""
import argparse
import json
import os
from pathlib import Path
import signal
import resource
import shutil
import subprocess
import sys
import time

from .common import DEFAULT_INPUT, DEFAULT_RUN, FACTORISATION, A1, check, exclusive, save, uses_factorisation


def resources():
    event=dict(peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1))
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            event["wsl_free_mib"]=int(line.split()[1])//1024
    cli=shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    try:
        result=subprocess.check_output([cli,"--query-gpu=memory.used,utilization.gpu,temperature.gpu",
                                        "--format=csv,noheader,nounits","-i","0"],
                                       text=True,timeout=2,stderr=subprocess.DEVNULL,start_new_session=True)
        for key,val in zip(("device_used_mib","gpu_percent","gpu_c"),result.split(",")):
            if val.strip().isdigit():
                event[key]=int(val)
    except (OSError,subprocess.SubprocessError):
        pass
    return event


def initial(args):
    paths = args.archive or sorted(DEFAULT_INPUT.glob("lichess-d4-*.7z"))
    check(paths, "No sealed volumes. Staged positions stay outside training.")
    ledger = []
    for p in paths:
        path = p.resolve(strict=True)
        ref = path.with_suffix(".7z.sha256").read_text().split()[0]
        check(path.suffix == ".7z" and len(ref)==64 and ref not in {a["sha256"] for a in ledger},
              "Expected distinct .7z archives with SHA-256 sidecars")
        ledger.append(dict(path=str(path),sha256=ref))
    check(1 <= args.workers <= 20, "Use 1 to 20 worker threads")
    check(1 <= args.batch_size <= 65536 and 1 <= args.hidden_size <= 512, "Invalid batch or hidden size")
    check(1 <= args.window_chunks <= 32 and 0 <= args.seed < 2**32, "Invalid window size or seed")
    cfg = dict(version=1, ledger=ledger, workers=args.workers, batch=args.batch_size,
                hidden=args.hidden_size, seed=args.seed, chunk=10000, window=args.window_chunks,
                cap=4, validation_permille=50, augment=["colour","horizontal_if_no_castling"],
                clip_cp=1200, lr=.001, optimizer="adamw", weight_decay=1e-5, huber=.1,
                model="halfkp_wp", shuffle="PCG64-volume-window-v1")
    if args.factorisation:
        cfg.update(version=2, factorisation=args.factorisation)
    if args.hidden2_size:
        check(cfg["hidden"]==512 and cfg.get("factorisation")==FACTORISATION,
              "A1 requires H512 and psqt-v1")
        cfg.update(A1)
    uses_factorisation(cfg)
    if args.baseline_dir:
        control=json.loads((args.baseline_dir/"run.json").read_text())
        result=json.loads((args.baseline_dir/"result.json").read_text())
        uses_factorisation(control)
        check(control["version"] == (2 if args.hidden2_size else 1) and result["epoch"]==1,
              "Expected a completed one-epoch control (v1 for E1, v2 E1 for A1)")
        # Allow relocating the archives without changing their content or order.
        def comparable(settings):
            return dict(settings, ledger=[a["sha256"] for a in settings["ledger"]])
        expected=dict(control,version=cfg["version"],factorisation=FACTORISATION)
        if args.hidden2_size:
            # E1 may itself have been matched to a v1 control.
            expected.pop("baseline",None)
            expected.update(A1)
        check(comparable(cfg)==comparable(expected),"Settings or archives differ from baseline")
        cfg["baseline"]=dict(run=result["run"],totals=result["totals"],step=result["step"])
        if args.hidden2_size:
            from .common import digest, sha
            from .source import LIB
            check(digest([control,sha(LIB)])==result["run"],
                  "E1 configuration or native encoder changed")
            panels=[]
            for idx,entry in enumerate(control["ledger"]):
                audit=json.loads((args.baseline_dir/f"audit-{idx:05d}.json").read_text())
                check(audit["run"]==result["run"] and audit["sha256"]==entry["sha256"]
                      and audit["offset"]==audit["totals"]["source"], "Incomplete E1 audit")
                panels.append(audit["panel"])
            from .verify import frozen_path, checkpoint_parameters
            import numpy as np
            path=frozen_path(args.baseline_dir,result).resolve()
            with np.load(path,allow_pickle=False) as data:
                checkpoint_parameters(data,control,result)
            cfg["baseline"].update(panels=panels,checkpoint=result["checkpoint"],
                                   path=str(path),mae_cp=result["mae_cp"])
    return cfg


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["start","resume","status","stop","audit"],nargs="?",default="status")
    p.add_argument("--run-dir",type=Path,default=DEFAULT_RUN)
    p.add_argument("--archive",type=Path,action="append",help="One corrected .7z, repeat in training order")
    p.add_argument("--workers",type=int,default=20)
    p.add_argument("--batch-size",type=int,default=65536)
    p.add_argument("--hidden-size",type=int,default=512)
    p.add_argument("--window-chunks",type=int,default=25)
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--factorisation", choices=[FACTORISATION],
                   help="Train shared piece-square weights and merge them on export (start/audit only)")
    p.add_argument("--hidden2-size",type=int,choices=[8],
                   help="A1 CReLU hidden layer with paired validation against frozen E1")
    p.add_argument("--baseline-dir", type=Path,
                   help="Check settings, archive hashes, counts and updates against a completed control")
    p.add_argument("--dry-run",action="store_true",
                   help="Check start settings and checksum sidecars without reading volumes or creating a run")
    p.add_argument("--save-seconds",type=int,default=300)
    p.add_argument("--pause-after-windows",type=int,default=0,help="Controlled interruption for recovery checks")
    p.add_argument("--watch",action="store_true",help="Follow status updates until training stops")
    args=p.parse_args()
    if args.hidden2_size and not (args.factorisation and args.baseline_dir):
        p.error("--hidden2-size requires --factorisation psqt-v1 and --baseline-dir pointing to E1")
    if args.factorisation and args.action not in ("start","audit"):
        p.error("Factorisation is set at start or audit. Resume uses the saved run settings.")
    if args.baseline_dir and not args.factorisation:
        p.error("--baseline-dir requires --factorisation on start or audit")
    root=args.run_dir.expanduser().resolve()
    if args.dry_run:
        if args.action!="start":
            p.error("--dry-run is only valid with start")
        check(not root.exists() or not any(root.iterdir()),"Choose an empty run directory")
        print(json.dumps(dict(run_dir=str(root),config=initial(args)),indent=2))
        return
    cfg_path=root/"run.json"
    status=root/"status.json"
    stop=root/"pause.request"
    if args.action=="status":
        print(root)
        if not status.exists():
            print("No training status yet.")
            return
        previous=None
        while True:
            event=json.loads(status.read_text())
            if previous!=event:
                print(json.dumps(event,indent=2),flush=True)
                previous=event
            if not args.watch or event["phase"] in ("complete","failed","paused","ready"):
                break
            try:
                with exclusive(root):
                    print("No active controller. Last saved status shown.")
                    break
            except RuntimeError:
                time.sleep(1)
        return
    if args.action=="stop":
        check(cfg_path.exists(),"Unknown run")
        stop.touch()
        print("Pause requested at the next safe boundary.")
        return
    check(args.save_seconds>0 and args.pause_after_windows>=0,"Invalid checkpoint limits")
    with exclusive(root):
        if args.action=="resume":
            check(not args.archive,"Resume uses the original archive list.")
            cfg=json.loads(cfg_path.read_text())
            uses_factorisation(cfg)
        else:
            check(not cfg_path.exists() and not any(f.name!=".lock" for f in root.iterdir()),
                  "Run already exists. Use resume or choose a new --run-dir.")
            cfg=initial(args)
            save(cfg_path,cfg)
        stop.unlink(missing_ok=True)
        def request_pause(*_):
            stop.touch()
        for sig in (signal.SIGINT,signal.SIGTERM):
            signal.signal(sig,request_pause)
        last_sample=-100.0
        def report(phase,**fields):
            nonlocal last_sample
            if time.monotonic()-last_sample>=15 or phase in ("checkpoint","complete"):
                fields.update(resources())
                last_sample=time.monotonic()
            event=dict(phase=phase,pid=os.getpid(),utc=time.time(),**fields)
            save(status,event)
            with (root/"events.jsonl").open("a") as f:
                print(json.dumps(event,allow_nan=False),file=f)
            print(phase,fields,flush=True)
        try:
            from .run import execute
            execute(root,cfg,args,report,stop)
        except Exception as e:
            report("failed",error=str(e))
            raise


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,RuntimeError) as e:
        sys.exit(str(e))
