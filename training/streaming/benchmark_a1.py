"""Matched Windows/Linux fixed-node search regression. Run from the repo root with -m."""
import argparse
from contextlib import closing, ExitStack
import json
from pathlib import Path
import re
import tempfile

from docs.uci_benchmark_runner import STANDARD_FENS, metric
from docs.uci_smoke_test import EngineSession, require


def equivalent_head(control, output):
    """Represent E1 exactly up to the 30000 cp engine clamp with eight CReLUs.

    Four adjacent intervals of width 8 in each direction cover [-32,32].
    Use a larger synthetic scale only here. Trained A1 scales stay <=32768.
    """
    with control.open("rb") as source, output.open("xb") as dest:
        require(source.readline().strip()==b"SHAKEYBOT_HALFKP_WP_QUANT_V1", "Expected E1 int16")
        require(source.readline().split()==[b"40960",b"512"],"Expected H512")
        require(source.readline().split()==[b"output_scale_cp",b"1200"],"Expected 1200 cp scale")
        qa=int(source.readline().split()[1])
        qw=int(source.readline().split()[1])
        dest.write(b"SHAKEYBOT_HALFKP_WP_2L_QUANT_V1\n40960 512 8\noutput_scale_cp 1200\n")
        dest.write(f"activation_scale {qa}\nlayer2_weight_scale {8*qw}\noutput_weight_scale 1\n".encode())
        for line in source:
            dest.write(line)
            if line.strip()==b"w2_i16":
                break
        w=list(map(int,source.readline().split()))
        require(len(w)==1024 and min(w)>-32768 and source.readline().strip()==b"b2_i64","Invalid E1 head")
        bias=int(source.readline())
        signs=[1,-1]*4
        def row(values):
            dest.write((" ".join(map(str,values))+"\n").encode())
        for value in w:
            row(value*sign for sign in signs)
        dest.write(b"b2_i64\n")
        row(sign*bias-(k//2)*8*qa*qw for k,sign in enumerate(signs))
        dest.write(b"w3_i16\n")
        row(8*sign for sign in signs)
        dest.write(b"b3_i64\n0\n")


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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("control","engine","candidate","output"):
        p.add_argument("--"+arg,type=Path,required=True)
    args=p.parse_args()
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp, ExitStack() as stack:
        equivalent=Path(tmp)/"equivalent.txt"
        equivalent_head(args.control,equivalent)
        engines={}
        for name,model in (("e1",args.control),("equivalent",equivalent),("a1",args.candidate)):
            session=stack.enter_context(closing(EngineSession(args.engine)))
            load(session,model)
            session.send("nnaccumtest")
            lines=ready(session)
            print(name,*lines,sep=" ",flush=True)
            require(any(re.search(r"nnaccumtest ok checks=363 failures=0",s) for s in lines),str(lines))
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
                a,b="e1","equivalent"
                for k in ("score","best","pv","depth","nodes","tt_hits","nnAccDelta"):
                    require(trial[a][-1][k]==trial[b][-1][k],f"Mismatch {n} {idx} {a} {b} {k}")
            trials.append(trial)
            print(f"Matched trial {n+1}/4",flush=True)
        def rate(rows):
            return round(sum(r["nodes"] for r in rows)/sum(r["nodes"]/r["nps"] for r in rows))
        nps={name:rate([r for trial in trials for r in trial[name]]) for name in engines}
        print(nps)
        with args.output.open("x") as f:
            json.dump(dict(fens=STANDARD_FENS,nps=nps,trials=trials),f,indent=2)


if __name__=="__main__":
    main()
