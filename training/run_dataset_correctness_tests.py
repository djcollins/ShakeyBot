#!/usr/bin/env python3
"""Run contract, audit, and cross-preprocessor golden tests."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
TRAINING = ROOT / "training"
TESTS = TRAINING / "tests"
GOLDEN = TESTS / "golden_valid.csv"


def run(command: list[str]) -> None:
    print("+ " + subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def run_expect_failure(command: list[str], name: str, expected_error: str | None = None) -> None:
    print("+ (expect failure) " + subprocess.list2cmdline(command), flush=True)
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
    if result.returncode == 0:
        raise AssertionError(f"{name} unexpectedly succeeded")
    if expected_error and expected_error not in result.stderr:
        raise AssertionError(f"{name}: expected {expected_error!r}, got {result.stderr!r}")


def check_cpp_reader(cpp: Path, temp: Path, reference: Path) -> None:
    """A worker chunk can cross a file boundary. Preserve order and source locations."""
    header, *rows = GOLDEN.read_text(encoding="utf-8").splitlines()
    first, second = temp / "first.csv", temp / "second.csv"
    first.write_bytes("\r\n".join([header, *rows[:4]]).encode())
    second.write_bytes("\r\n".join([header, *rows[4:]]).encode())
    command = [
        str(cpp), "--input", str(first), str(second), "--workers", "3", "--chunk-rows", "3",
        "--shard-rows", "7", "--validation-permille", "300", "--clip-cp", "3000",
        "--augment-color-flip", "--augment-horizontal-flip",
    ]
    output = temp / "cpp_multiple_inputs"
    run([*command, "--max-rows", "3700000000", "--output-dir", str(output)])
    assert_manifest(output, "HalfKP")
    expected = {path.name: path.read_bytes() for path in reference.glob("*.npz")}
    actual = {path.name: path.read_bytes() for path in output.glob("*.npz")}
    if actual != expected:
        raise AssertionError("Splitting input across files changed C++ chunks or row order")

    # Row 6 belongs to the same chunk as the last row of first.csv.
    for index, (bad_row, reason) in enumerate([
        ("missing comma", "invalid CSV row"),
        ("bad,1.0", "training FEN must contain exactly six fields"),
        (rows[5] + "x", "label must be numeric"),
    ]):
        second.write_bytes("\r\n".join([header, rows[4], bad_row, *rows[6:]]).encode())
        failed = temp / f"cpp_bad_input_{index}"
        run_expect_failure([*command, "--output-dir", str(failed)], "C++ worker validation",
                           f"{second}:3: {reason}")
        if (failed / "manifest.json").exists():
            raise AssertionError("Failed C++ preprocessing published a manifest")

    limited = temp / "cpp_row_limit"
    run([*command, "--max-rows", "5", "--output-dir", str(limited)])
    if json.loads((limited / "manifest.json").read_text(encoding="utf-8"))["source_rows"] != 5:
        raise AssertionError("C++ reader failed to stop at the requested row limit")


def shard_records(directory: Path, prefix: str) -> Counter[bytes]:
    records: Counter[bytes] = Counter()
    for path in sorted(directory.glob(f"{prefix}_*.npz")):
        with np.load(path) as data:
            for row in range(len(data["target_norm"])):
                fields = [data["indices"][row].tobytes(), data["mask"][row].tobytes()]
                if "stm" in data:
                    fields.append(data["stm"][row].tobytes())
                fields.append(data["target_norm"][row].tobytes())
                records[b"".join(fields)] += 1
    return records


def assert_shards_equal(reference: Path, candidate: Path, name: str) -> None:
    for prefix in ("train", "val"):
        expected = shard_records(reference, prefix)
        actual = shard_records(candidate, prefix)
        if actual != expected:
            raise AssertionError(
                f"{name} {prefix} differs: expected_rows={sum(expected.values())} "
                f"actual_rows={sum(actual.values())} missing={sum((expected - actual).values())} "
                f"extra={sum((actual - expected).values())}"
            )


def assert_manifest(path: Path, expected_feature: str | None, expected_rows: int = 38) -> None:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    required = {
        "data_contract_version": 1,
        "raw_label_unit": "pawns",
        "label_pov": "white",
        "validation_hash": "fnv1a64_canonical_symmetry_v1",
        "source_rows": 11,
        "rows": expected_rows,
        "train_rows": 8,
        "val_rows": 30,
    }
    if expected_feature is not None:
        required["feature_set"] = expected_feature
    for key, expected in required.items():
        if manifest.get(key) != expected:
            raise AssertionError(f"{path}: {key}={manifest.get(key)!r}, expected {expected!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpp-binary", help="release C++ HalfKP preprocessor; auto-detected when present")
    parser.add_argument("--skip-cpp", action="store_true")
    args = parser.parse_args()
    python = sys.executable

    run([python, "-m", "unittest", "training.tests.test_dataset_contract", "training.tests.test_dataset_audit", "-v"])
    for test in ("test-encoder", "test-labels", "test-augmentation"):
        run([python, str(TRAINING / "halfkp_train.py"), test])

    default_cpp = TRAINING / "tools" / "halfkp_preprocess_cpp" / "build" / "bin" / (
        "halfkp_preprocess.exe" if sys.platform == "win32" else "halfkp_preprocess"
    )
    cpp = None if args.skip_cpp else Path(args.cpp_binary).resolve() if args.cpp_binary else default_cpp
    if cpp is not None and not cpp.is_file():
        print(f"warning: C++ parity skipped; binary not found: {cpp}", file=sys.stderr)
        cpp = None

    with tempfile.TemporaryDirectory(prefix="shakeybot_dataset_test_") as temporary:
        temp = Path(temporary)
        report = temp / "audit.json"
        run([
            python, str(TRAINING / "dataset_audit.py"), "--input", str(GOLDEN),
            "--report", str(report), "--provenance", str(TESTS / "golden_provenance.json"),
            "--require-provenance", "--validation-permille", "300", "--augment-horizontal-flip",
        ])
        if json.loads(report.read_text(encoding="utf-8"))["status"] != "pass":
            raise AssertionError("golden audit did not pass")

        common = [
            "--input", str(GOLDEN), "--shard-rows", "7", "--validation-permille", "300",
            "--clip-cp", "3000", "--augment-color-flip", "--augment-horizontal-flip",
        ]
        serial = temp / "halfkp_serial"
        parallel = temp / "halfkp_parallel"
        run([python, str(TRAINING / "halfkp_train.py"), "preprocess", *common,
             "--output-dir", str(serial)])
        run([python, str(TRAINING / "halfkp_train.py"), "preprocess-parallel", *common,
             "--output-dir", str(parallel), "--workers", "2", "--chunk-rows", "3", "--compression", "none"])
        assert_manifest(serial, "HalfKP")
        assert_manifest(parallel, "HalfKP")
        assert_shards_equal(serial, parallel, "HalfKP Python parallel")

        if cpp is not None:
            cpp_output = temp / "halfkp_cpp"
            run([str(cpp), *common, "--output-dir", str(cpp_output), "--workers", "2",
                 "--chunk-rows", "3", "--compression", "none"])
            assert_manifest(cpp_output, "HalfKP")
            assert_shards_equal(serial, cpp_output, "HalfKP C++")
            check_cpp_reader(cpp, temp, cpp_output)
            invalid_cases = json.loads((TESTS / "golden_cases.json").read_text(encoding="utf-8"))["invalid"]
            for index, case in enumerate(invalid_cases):
                invalid_csv = temp / f"invalid_{index}.csv"
                invalid_csv.write_text(f"board,cp\n{case['fen']},{case['raw_pawns']}\n", encoding="utf-8")
                run_expect_failure([
                    str(cpp), "--input", str(invalid_csv), "--output-dir", str(temp / f"invalid_out_{index}"),
                    "--workers", "1", "--chunk-rows", "1", "--compression", "none",
                ], f"C++ invalid golden case {index}")

    print("dataset correctness suite: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
