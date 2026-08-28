#!/usr/bin/env python3
"""Small UCI correctness/robustness smoke test for a built ShakeyBot binary."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path
from typing import Callable


class EngineSession:
    def __init__(self, executable: Path) -> None:
        self.process = subprocess.Popen(
            [str(executable)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

    def send(self, command: str) -> None:
        if self.process.stdin is None:
            raise RuntimeError("engine stdin is unavailable")
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def read_until(self, predicate: Callable[[str], bool]) -> list[str]:
        lines: list[str] = []
        if self.process.stdout is None:
            raise RuntimeError("engine stdout is unavailable")
        while True:
            raw = self.process.stdout.readline()
            if raw == "":
                raise RuntimeError(f"engine exited unexpectedly ({self.process.poll()})")
            line = raw.rstrip("\r\n")
            lines.append(line)
            if predicate(line):
                return lines

    def close(self) -> None:
        if self.process.poll() is None:
            try:
                self.send("quit")
                self.process.wait(timeout=5)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait(timeout=5)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def bestmove(lines: list[str]) -> str:
    line = next((line for line in reversed(lines) if line.startswith("bestmove ")), "")
    require(bool(line), "missing bestmove")
    return line


def run(engine: Path, skip_neural: bool) -> None:
    session = EngineSession(engine)
    passed = 0

    def mark(name: str) -> None:
        nonlocal passed
        passed += 1
        print(f"PASS {name}", flush=True)

    try:
        session.send("uci")
        lines = session.read_until(lambda line: line == "uciok")
        require("id name ShakeyBot 2.1.0" in lines, "unexpected or missing UCI engine identity")
        advertised_options = [line for line in lines if line.startswith("option name ")]
        advertised_names = {
            line.split("option name ", 1)[1].split(" type ", 1)[0]
            for line in advertised_options
        }
        expected_names = {
            "Hash", "Ponder", "MoveOverhead", "SearchDepth", "EvalBackend",
            "NeuralModelPath", "SyzygyPath", "SyzygyProbeLimit", "SyzygyRootProbe",
        }
        require(advertised_names == expected_names,
                f"unexpected advertised UCI options: {sorted(advertised_names)}")
        session.send("setoption name EvalBackend value hce")
        session.send("setoption name SyzygyProbeLimit value 0")
        session.send("setoption name LMRBase value 150")
        session.send("isready")
        lines = session.read_until(lambda line: line == "readyok")
        require(not any("setoption rejected:" in line for line in lines),
                "advanced setoption compatibility failed")
        mark("handshake")

        session.send("setoption name SearchDepth value invalid")
        lines = session.read_until(lambda line: line.startswith("info string setoption rejected:"))
        require("rejected" in lines[-1], "malformed integer was not rejected")
        session.send("setoption name Ponder value perhaps")
        lines = session.read_until(lambda line: line.startswith("info string setoption rejected:"))
        require("boolean" in lines[-1], "malformed boolean was not rejected")
        session.send("isready")
        session.read_until(lambda line: line == "readyok")
        mark("malformed-options")

        invalid_positions = [
            "position fen 4k3/8/8/8/8/8/8/4K2 w - - 0 1",
            "position fen 8/8/8/8/8/8/8/8 w - - 0 1",
            "position fen 8/8/8/8/8/8/4k3/4K3 w - - 0 1",
            "position fen 4k3/8/8/8/8/8/8/4K3 w K - 0 1",
            "position startpos moves e2e5",
        ]
        for command in invalid_positions:
            session.send(command)
            session.read_until(lambda line: line.startswith("info string position rejected:"))
        mark("transactional-position-validation")

        for limit in (10, 999, 1000, 1001, 4096):
            session.send("ucinewgame")
            session.send("position startpos")
            session.send(f"go nodes {limit}")
            lines = session.read_until(lambda line: line.startswith("bestmove "))
            go_line = next((line for line in lines if line.startswith("[GO]")), "")
            match = re.search(r"\bnodes=(\d+)", go_line)
            require(match is not None, f"missing node telemetry for limit {limit}")
            require(int(match.group(1)) == limit,
                    f"node limit {limit} produced {match.group(1)} nodes")
        mark("exact-node-limits")

        session.send("position startpos moves e2e4 e7e5")
        session.send("go depth 1")
        require(bestmove(session.read_until(lambda line: line.startswith("bestmove "))) != "bestmove 0000",
                "valid move list produced no move")
        session.send("position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
        session.send("go depth 1")
        require(bestmove(session.read_until(lambda line: line.startswith("bestmove "))) == "bestmove 0000",
                "checkmate did not produce bestmove 0000")
        mark("valid-position-and-terminal-state")

        session.send("setoption name Ponder value true")
        session.send("position startpos")
        session.send("go depth 5")
        normal = bestmove(session.read_until(lambda line: line.startswith("bestmove ")))
        match = re.fullmatch(r"bestmove (\S+) ponder (\S+)", normal)
        require(match is not None, "normal search did not supply a ponder move")
        session.send(f"position startpos moves {match.group(1)} {match.group(2)}")
        session.send("go ponder wtime 5000 btime 5000")
        session.read_until(lambda line: line.startswith("info depth 3 "))
        session.send("ponderhit")
        require(bestmove(session.read_until(lambda line: line.startswith("bestmove "))) != "bestmove 0000",
                "ponderhit produced no legal move")
        mark("ponder-flow")

        if not skip_neural:
            session.send("setoption name EvalBackend value neural_halfkp_quant_accum")
            session.send("isready")
            session.read_until(lambda line: line == "readyok")
            session.send("nnaccumtest")
            lines = session.read_until(lambda line: line.startswith("info string nnaccumtest ok ") or
                                                    line.startswith("info string nnaccumtest failed "))
            require(lines[-1].startswith("info string nnaccumtest ok "), lines[-1])
            mark("neural-accumulator")

        print(f"PASS all ({passed} groups)")
    finally:
        session.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default="build/bin/ShakeyBot.exe")
    parser.add_argument("--skip-neural", action="store_true")
    args = parser.parse_args()

    engine = Path(args.engine).resolve()
    if not engine.is_file():
        print(f"Engine not found: {engine}")
        return 2
    try:
        run(engine, args.skip_neural)
    except Exception as error:
        print(f"FAIL {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
