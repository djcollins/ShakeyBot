"""Matched Windows/Linux fixed-node search regression. Run from the repo root with -m."""
import argparse
from contextlib import closing, ExitStack
import json
from pathlib import Path
import re
import tempfile

from docs.uci_benchmark_runner import STANDARD_FENS, metric
from docs.uci_smoke_test import EngineSession, require


def equivalent_pair(control, wp, stm):
    """Tie the halves to a and -a, bias zero. Both formats now give identical White scores."""
    with control.open("rb") as source, wp.open("xb") as left, stm.open("xb") as right:
        require(source.readline().strip()==b"SHAKEYBOT_HALFKP_WP_QUANT_V1", "Expected E1 int16")
        left.write(b"SHAKEYBOT_HALFKP_WP_QUANT_V1\n")
        right.write(b"SHAKEYBOT_HALFKP_STM_QUANT_V1\n")
        for line in source:
            left.write(line)
            right.write(line)
            if line.strip()==b"w2_i16":
                break
        w=list(map(int,source.readline().split()))
        require(len(w)==1024 and source.readline().strip()==b"b2_i64", "Expected H512")
        a=[max(-32767,min(32767,round((x-y)/2))) for x,y in zip(w[:512],w[512:])]
        tail=(" ".join(map(str,a+[-x for x in a]))+"\nb2_i64\n0\n").encode()
        left.write(tail)
        right.write(tail)


def ready(session):
    session.send("isready")
    return session.read_until(lambda s:s=="readyok")


def load(session, model, path_first=False):
    commands=["setoption name EvalBackend value neural_halfkp_quant_accum",
              f"setoption name NeuralModelPath value {model.resolve()}"]
    session.send("setoption name Hash value 256")
    session.send("setoption name SyzygyProbeLimit value 0")
    for cmd in (reversed(commands) if path_first else commands):
        session.send(cmd)
    lines=ready(session)
    require(any("NeuralModelPath loaded" in line for line in lines),str(lines))
    require(not any("failed" in line or "rejected" in line for line in lines),str(lines))


def search(session, fen, nodes):
    session.send("ucinewgame")
    ready(session)
    session.send("position fen "+fen)
    session.send(f"go nodes {nodes}")
    lines=session.read_until(lambda s:s.startswith("bestmove "))
    go=next(line for line in lines if line.startswith("[GO]"))
    result={k:metric(go,k,float if k=="nps" else int) for k in ("score","depth","nodes","tt_hits","nnAccDelta","nnAccCheckFail","nps")}
    pv=next(line.split(" pv ")[1] for line in reversed(lines) if " pv " in line)
    result.update(best=lines[-1].split()[1],pv=pv)
    require(result["nodes"]==nodes and result["nnAccCheckFail"]==0 and
            result["nnAccDelta"]>0 and result["nps"]>0 and
            not any("rejected" in line for line in lines),str(lines))
    return result


def check_reload(exe, wp, stm, tmp):
    # Use a private copy. A failed explicit same-path reload must block go.
    import shutil
    path=tmp/"reload.txt"
    shutil.copyfile(stm,path)
    with closing(EngineSession(exe)) as session:
        load(session,path,True)
        path.write_text("SHAKEYBOT_HALFKP_STM_QUANT_V1\n40960 512\n")
        session.send(f"setoption name NeuralModelPath value {path.resolve()}")
        session.send("go nodes 500")
        lines=session.read_until(lambda s:s.startswith("bestmove "))
        require(lines[-1]=="bestmove 0000" and any("load failed" in s for s in lines),str(lines))
        load(session,wp)
        search(session,STANDARD_FENS[0],20000)
        session.send("setoption name NeuralModelPath value")
        session.send("go nodes 500")
        require(session.read_until(lambda s:s.startswith("bestmove "))[-1]=="bestmove 0000","unload")
        load(session,stm)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("control","engine","model","pilot","output"):
        p.add_argument("--"+arg,type=Path,required=True)
    args=p.parse_args()
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp, ExitStack() as stack:
        tmp=Path(tmp)
        wp,stm=tmp/"wp.txt",tmp/"stm.txt"
        equivalent_pair(args.model,wp,stm)
        check_reload(args.engine,wp,stm,tmp)
        with closing(EngineSession(args.engine)) as session:
            load(session,args.pilot)
            session.send("nnaccumtest")
            lines=ready(session)
            print(*lines,sep="\n",flush=True)
            require(any(re.search(r"nnaccumtest ok checks=363 failures=0",s) for s in lines),str(lines))
            pilot=[search(session,fen,200000) for fen in STANDARD_FENS]
        engines={}
        for name,exe,model in (("original",args.control,args.model),("legacy",args.engine,args.model),
                               ("control_wp",args.control,wp),("wp",args.engine,wp),("stm",args.engine,stm)):
            session=stack.enter_context(closing(EngineSession(exe)))
            load(session,model)
            search(session,STANDARD_FENS[0],20000)
            engines[name]=session
        trials=[]
        for n in range(4):
            trial={name:[] for name in engines}
            for idx,fen in enumerate(STANDARD_FENS):
                order=list(engines)
                offset=(idx+n//2)%len(order)
                order=order[offset:]+order[:offset]
                for name in (reversed(order) if n%2 else order):
                    trial[name].append(search(engines[name],fen,200000))
                for a,b in (("original","legacy"),("control_wp","wp"),("wp","stm")):
                    for k in ("score","best","pv","depth","nodes","tt_hits","nnAccDelta"):
                        require(trial[a][-1][k]==trial[b][-1][k],f"Mismatch {n} {idx} {a} {b} {k}")
            trials.append(trial)
            print(f"Matched trial {n+1}/4",flush=True)
        def rate(rows):
            return round(sum(r["nodes"] for r in rows)/sum(r["nodes"]/r["nps"] for r in rows))
        nps={name:rate([r for trial in trials for r in trial[name]]) for name in engines}
        print(nps)
        with args.output.open("x") as f:
            json.dump(dict(fens=STANDARD_FENS,nps=nps,trials=trials,pilot=pilot),f,indent=2)


if __name__=="__main__":
    main()
