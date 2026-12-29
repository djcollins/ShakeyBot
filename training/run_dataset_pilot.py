#!/usr/bin/env python3
"""Audit, preprocess, integrity-check, and tiny-train a representative dataset sample."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

try:
    from training import dataset_contract as contract
except ImportError:
    import dataset_contract as contract


TRAINING = Path(__file__).resolve().parent
ROOT = TRAINING.parent


def run(command: list[str]) -> None:
    print("+ " + subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def verify_audited_sources(report_path: Path) -> None:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "pass":
        raise ValueError(f"audit report is not approved: {report_path}")
    if report.get("data_contract_version") != contract.DATA_CONTRACT_VERSION:
        raise ValueError("audit report uses a different data contract")
    for source in report.get("source_files", []):
        path = Path(source["path"])
        actual_size = path.stat().st_size
        actual_sha256 = contract.sha256_file(path)
        if actual_size != source.get("bytes") or actual_sha256 != source.get("sha256"):
            raise ValueError(f"audited source changed before/during preprocessing: {path}")


def bind_audit_to_manifest(shard_dir: Path, report_path: Path) -> None:
    manifest_path = shard_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["audit_report"] = str(report_path.resolve())
    manifest["audit_report_sha256"] = contract.sha256_file(report_path)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, help="representative CSV files or directories")
    parser.add_argument("--provenance", required=True)
    parser.add_argument("--work-dir", required=True, help="must not already contain pilot outputs")
    parser.add_argument("--trainer", choices=("halfkp",), default="halfkp")
    parser.add_argument("--max-source-rows", type=int, default=1_000_000)
    parser.add_argument("--validation-permille", type=int, default=50)
    parser.add_argument("--clip-cp", type=float, default=3000.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-rows", type=int, default=50_000)
    parser.add_argument("--shard-rows", type=int, default=200_000)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--max-train-batches", type=int, default=10)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--duplicate-db", help="optional SQLite database for complete duplicate tracking")
    parser.add_argument("--max-clipping-fraction", type=float)
    parser.add_argument("--max-abs-raw-mean-pawns", type=float)
    parser.add_argument("--max-stm-imbalance", type=float)
    args = parser.parse_args()

    if importlib.util.find_spec("jax") is None or importlib.util.find_spec("optax") is None:
        raise RuntimeError("pilot training requires JAX and Optax; install the matching training requirements first")
    if args.max_source_rows < 1 or args.workers < 1 or args.batch_size < 1:
        raise ValueError("pilot row, worker, and batch counts must be positive")

    work_dir = Path(args.work_dir).resolve()
    if work_dir.exists() and any(work_dir.iterdir()):
        raise FileExistsError(f"pilot work directory must be empty: {work_dir}")
    work_dir.mkdir(parents=True, exist_ok=True)
    report = work_dir / "audit.json"
    shards = work_dir / "shards"
    model = work_dir / "model"

    audit_command = [
        sys.executable, str(TRAINING / "dataset_audit.py"), "--input", *args.input,
        "--report", str(report), "--provenance", args.provenance, "--require-provenance",
        "--max-rows", str(args.max_source_rows), "--validation-permille", str(args.validation_permille),
        "--clip-cp", str(args.clip_cp), "--augment-horizontal-flip",
        "--min-accepted-rows", str(args.batch_size), "--min-validation-rows", "1",
    ]
    if args.duplicate_db:
        audit_command.extend(("--duplicate-db", args.duplicate_db))
    for option, value in (
        ("--max-clipping-fraction", args.max_clipping_fraction),
        ("--max-abs-raw-mean-pawns", args.max_abs_raw_mean_pawns),
        ("--max-stm-imbalance", args.max_stm_imbalance),
    ):
        if value is not None:
            audit_command.extend((option, str(value)))
    run(audit_command)

    script = TRAINING / "halfkp_train.py"
    run([
        sys.executable, str(script), "preprocess-parallel", "--input", *args.input,
        "--output-dir", str(shards), "--label-mode", "cp_clip", "--clip-cp", str(args.clip_cp),
        "--augment-color-flip", "--augment-horizontal-flip", "--workers", str(args.workers),
        "--chunk-rows", str(args.chunk_rows), "--shard-rows", str(args.shard_rows),
        "--validation-permille", str(args.validation_permille), "--max-rows", str(args.max_source_rows),
        "--compression", "none",
    ])
    verify_audited_sources(report)
    bind_audit_to_manifest(shards, report)

    run([
        sys.executable, str(script), "train", "--shard-dir", str(shards),
        "--validation-shard-dir", str(shards), "--output-dir", str(model), "--epochs", "1",
        "--batch-size", str(args.batch_size), "--hidden-size", str(args.hidden_size),
        "--max-train-batches", str(args.max_train_batches), "--full-validation-interval", "1",
        "--quick-validation-rows", "0", "--prefetch-batches", "0", "--checkpoint-interval", "0",
    ])
    print(f"dataset pilot: PASS; audit={report} shards={shards} model={model}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
