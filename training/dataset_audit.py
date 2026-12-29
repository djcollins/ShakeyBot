#!/usr/bin/env python3
"""Stream and audit ShakeyBot raw training CSVs against the data contract."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import re
import sqlite3
import sys
import time
from typing import Iterable

try:
    from training import dataset_contract as contract
except ImportError:
    import dataset_contract as contract


RAW_BINS = (-math.inf, -30, -10, -5, -2, -1, -0.5, 0, 0.5, 1, 2, 5, 10, 30, math.inf)
TARGET_BINS = (-math.inf, -1, -0.5, -0.2, -0.05, 0, 0.05, 0.2, 0.5, 1, math.inf)
PROVENANCE_FIELDS = (
    "dataset_id", "producer", "engine", "engine_version", "label_method",
    "selection_method", "mate_score_conversion",
)
PIECE_VALUES = {"P": 1, "N": 3, "B": 3, "R": 5, "Q": 9,
                "p": 1, "n": 3, "b": 3, "r": 5, "q": 9}


def iter_csv_files(inputs: Iterable[str]) -> list[Path]:
    files: list[Path] = []
    for raw in inputs:
        path = Path(raw)
        if path.is_dir():
            files.extend(sorted(path.glob("*.csv")))
        else:
            files.append(path)
    unique = list(dict.fromkeys(path.resolve() for path in files))
    if not unique:
        raise ValueError("no CSV files found")
    missing = [str(path) for path in unique if not path.is_file()]
    if missing:
        raise ValueError(f"input files do not exist: {', '.join(missing)}")
    return unique


def bin_name(low: float, high: float) -> str:
    def fmt(value: float) -> str:
        if value == -math.inf:
            return "-inf"
        if value == math.inf:
            return "+inf"
        return f"{value:g}"
    return f"[{fmt(low)},{fmt(high)})"


def add_histogram(counter: Counter[str], value: float, edges: tuple[float, ...]) -> None:
    for low, high in zip(edges, edges[1:]):
        if low <= value < high or (high == math.inf and value == high):
            counter[bin_name(low, high)] += 1
            return


def error_category(message: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "_", message.lower()).strip("_")
    return text[:100] or "unknown"


class Reservoir:
    def __init__(self, capacity: int, seed: int = 0x5A4B3) -> None:
        self.capacity = capacity
        self.values: list[float] = []
        self.seen = 0
        self.rng = random.Random(seed)

    def add(self, value: float) -> None:
        self.seen += 1
        if len(self.values) < self.capacity:
            self.values.append(value)
            return
        replacement = self.rng.randrange(self.seen)
        if replacement < self.capacity:
            self.values[replacement] = value

    def summary(self) -> dict[str, float | int | None]:
        if not self.values:
            return {"sample_rows": 0, "min": None, "p01": None, "p10": None, "median": None,
                    "p90": None, "p99": None, "max": None}
        ordered = sorted(self.values)
        def percentile(fraction: float) -> float:
            return ordered[round(fraction * (len(ordered) - 1))]
        return {
            "sample_rows": len(ordered), "min": ordered[0], "p01": percentile(0.01),
            "p10": percentile(0.10), "median": percentile(0.50), "p90": percentile(0.90),
            "p99": percentile(0.99), "max": ordered[-1],
        }


@dataclass
class DuplicateStats:
    exact_duplicates: int = 0
    exact_conflicts: int = 0
    symmetry_duplicates: int = 0
    symmetry_conflicts: int = 0
    tracking_complete: bool = True


class DuplicateTracker:
    def __init__(self, tolerance: float, memory_limit: int, sqlite_path: Path | None,
                 corrected_volume: bool = False) -> None:
        self.tolerance = tolerance
        self.memory_limit = memory_limit
        self.corrected_volume = corrected_volume
        self.ranges: dict[str, tuple[int, int]] = {}
        self.exact: dict[str, float] = {}
        self.symmetry: dict[str, float] = {}
        self.stats = DuplicateStats()
        self.db: sqlite3.Connection | None = None
        if sqlite_path is not None:
            sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(sqlite_path)
            self.db.execute("PRAGMA journal_mode=WAL")
            if corrected_volume:
                self.db.execute("CREATE TABLE IF NOT EXISTS fen_ranges (fen TEXT PRIMARY KEY, low INTEGER, high INTEGER)")
                self.db.execute("DELETE FROM fen_ranges")
                return
            self.db.execute("CREATE TABLE IF NOT EXISTS exact_rows (key TEXT PRIMARY KEY, label REAL NOT NULL)")
            self.db.execute("CREATE TABLE IF NOT EXISTS symmetry_rows (key TEXT PRIMARY KEY, label REAL NOT NULL)")
            self.db.execute("DELETE FROM exact_rows")
            self.db.execute("DELETE FROM symmetry_rows")

    def _observe(self, table: str, memory: dict[str, float], key: str, label: float) -> tuple[bool, bool]:
        if self.db is not None:
            row = self.db.execute(f"SELECT label FROM {table} WHERE key = ?", (key,)).fetchone()
            if row is None:
                self.db.execute(f"INSERT INTO {table}(key, label) VALUES (?, ?)", (key, label))
                return False, False
            return True, abs(float(row[0]) - label) > self.tolerance
        previous = memory.get(key)
        if previous is not None:
            return True, abs(previous - label) > self.tolerance
        if len(memory) < self.memory_limit:
            memory[key] = label
        else:
            self.stats.tracking_complete = False
        return False, False

    def _observe_range(self, fen: str, cp: int) -> None:
        if self.db is None:
            prior = self.ranges.get(fen)
        else:
            prior = self.db.execute("SELECT low, high FROM fen_ranges WHERE fen=?", (fen,)).fetchone()
        low, high = (cp, cp) if prior is None else (min(prior[0], cp), max(prior[1], cp))
        if prior is not None:
            self.stats.exact_duplicates += 1
            if prior[1] - prior[0] < 100 <= high - low:
                self.stats.exact_conflicts += 1
            if prior == (low, high):
                return
        if self.db is not None:
            self.db.execute("INSERT OR REPLACE INTO fen_ranges VALUES (?, ?, ?)", (fen, low, high))
        elif prior is not None or len(self.ranges) < self.memory_limit:
            self.ranges[fen] = (low, high)
        else:
            self.stats.tracking_complete = False

    def observe(self, fen: str, raw_pawns: float, include_horizontal: bool) -> None:
        if self.corrected_volume:
            cp = round(raw_pawns * 100)
            if abs(raw_pawns * 100 - cp) > 1e-8:
                raise ValueError("corrected volume requires whole centipawns")
            self._observe_range(fen, cp)
            return
        exact_duplicate, exact_conflict = self._observe(
            "exact_rows", self.exact, contract.position_identity(fen), raw_pawns,
        )
        if exact_duplicate:
            self.stats.exact_duplicates += 1
        if exact_conflict:
            self.stats.exact_conflicts += 1
        symmetry_key, sign = contract.canonical_example_identity(fen, include_horizontal)
        symmetry_duplicate, symmetry_conflict = self._observe(
            "symmetry_rows", self.symmetry, symmetry_key, raw_pawns * sign,
        )
        if symmetry_duplicate:
            self.stats.symmetry_duplicates += 1
        if symmetry_conflict:
            self.stats.symmetry_conflicts += 1

    def close(self) -> None:
        if self.db is not None:
            self.db.commit()
            self.db.close()


def check_symmetry_invariants(fen: str, raw: float, include_horizontal: bool) -> None:
    key = contract.symmetry_canonical_split_key(fen, include_horizontal)
    bucket = contract.validation_bucket(fen, include_horizontal)
    for transformed, sign in contract.symmetry_variants(fen, include_horizontal):
        contract.validate_training_example(transformed, raw * sign)
        if contract.symmetry_canonical_split_key(transformed, include_horizontal) != key:
            raise ValueError("symmetry canonical key mismatch")
        if contract.validation_bucket(transformed, include_horizontal) != bucket:
            raise ValueError("symmetry split bucket mismatch")


def corrected_files(provenance: dict | None) -> dict[str, str] | None:
    if not provenance or provenance.get("producer") != "ShakeyBotData" or "corrections" not in provenance:
        return None
    policy = provenance["corrections"]["policy"]
    required = dict(version=1, identity="all six FEN fields", spread_cp=100, depth=6,
                    scope="one volume", pov="white", reset="ucinewgame per position", mate_cp=3000)
    if any(policy.get(k) != v for k, v in required.items()):
        raise ValueError("unknown ShakeyBotData correction policy")
    return {name: ref["sha256"] for part in provenance["parts"]
            for name, ref in part["files"].items() if name.endswith(".csv")}


def audit(args: argparse.Namespace) -> tuple[dict[str, object], bool]:
    files = iter_csv_files(args.input)
    provenance: dict[str, object] | None = None
    missing_provenance = list(PROVENANCE_FIELDS)
    if args.provenance:
        provenance = json.loads(Path(args.provenance).read_text(encoding="utf-8"))
        missing_provenance = [field for field in PROVENANCE_FIELDS if not provenance.get(field)]

    corrected = corrected_files(provenance)
    tracker = DuplicateTracker(args.conflict_tolerance_pawns, args.duplicate_memory_rows,
                               Path(args.duplicate_db) if args.duplicate_db else None,
                               corrected_volume=corrected is not None)
    rejected = Counter()
    rejected_samples: list[dict[str, object]] = []
    raw_hist: Counter[str] = Counter()
    target_hist: Counter[str] = Counter()
    stm = Counter()
    stm_raw_sum = Counter()
    stm_label_sign: dict[str, Counter[str]] = {"w": Counter(), "b": Counter()}
    piece_counts = Counter()
    material_hist = Counter()
    split_counts = Counter()
    raw_sample = Reservoir(args.sample_rows)
    target_sample = Reservoir(args.sample_rows, seed=0x5A4B4)
    accepted = clipped = total = 0
    raw_sum = raw_sum_sq = 0.0
    material_sum = material_sum_sq = material_label_sum = 0.0
    started = time.perf_counter()
    source_files: list[dict[str, object]] = []

    try:
        stop = False
        for path in files:
            source_files.append({
                "path": str(path), "bytes": path.stat().st_size, "sha256": contract.sha256_file(path),
            })
            with path.open("r", encoding="utf-8", newline="") as stream:
                header = stream.readline().rstrip("\r\n")
                if header != contract.CSV_HEADER:
                    raise ValueError(f"{path}: expected exact header {contract.CSV_HEADER!r}, got {header!r}")
                for line_number, line in enumerate(stream, 2):
                    if args.max_rows and total >= args.max_rows:
                        stop = True
                        break
                    total += 1
                    try:
                        fen, raw = contract.parse_csv_row(line)
                        info = contract.validate_training_example(fen, raw)
                        check_symmetry_invariants(fen, raw, args.augment_horizontal_flip)
                        target, was_clipped = contract.normalize_label(
                            raw, args.label_mode, args.clip_cp, args.label_pawn_scale, args.clip_pawns,
                        )
                        tracker.observe(fen, raw, args.augment_horizontal_flip)
                    except (ValueError, OverflowError) as exc:
                        category = error_category(str(exc))
                        rejected[category] += 1
                        if len(rejected_samples) < args.rejected_samples:
                            rejected_samples.append({"file": str(path), "line": line_number, "error": str(exc)})
                        continue

                    accepted += 1
                    clipped += int(was_clipped)
                    raw_sum += raw
                    raw_sum_sq += raw * raw
                    raw_sample.add(raw)
                    target_sample.add(target)
                    add_histogram(raw_hist, raw, RAW_BINS)
                    add_histogram(target_hist, target, TARGET_BINS)
                    stm[info.side_to_move] += 1
                    stm_raw_sum[info.side_to_move] += raw
                    label_sign = "positive" if raw > 0 else "negative" if raw < 0 else "zero"
                    stm_label_sign[info.side_to_move][label_sign] += 1
                    for piece, count in info.piece_counts.items():
                        piece_counts[piece] += count
                    material = sum(info.piece_counts[piece] * value for piece, value in PIECE_VALUES.items())
                    material_hist[str(material)] += 1
                    white_material = sum(info.piece_counts[piece] * PIECE_VALUES[piece] for piece in "PNBRQ")
                    black_material = sum(info.piece_counts[piece] * PIECE_VALUES[piece] for piece in "pnbrq")
                    material_advantage = float(white_material - black_material)
                    material_sum += material_advantage
                    material_sum_sq += material_advantage * material_advantage
                    material_label_sum += material_advantage * raw
                    split_counts["validation" if contract.is_validation_position(
                        fen, args.validation_permille, args.augment_horizontal_flip) else "train"] += 1
            if stop:
                break
    finally:
        tracker.close()

    elapsed = time.perf_counter() - started
    variance = max(0.0, raw_sum_sq / accepted - (raw_sum / accepted) ** 2) if accepted else 0.0
    failures: list[str] = []
    if corrected is not None:
        for source in source_files:
            if corrected.get(Path(source["path"]).name) != source["sha256"]:
                failures.append(f"corrected volume hash mismatch for {source['path']}")
    rejected_count = total - accepted
    conflicts = tracker.stats.exact_conflicts + tracker.stats.symmetry_conflicts
    if rejected_count > args.max_rejected_rows:
        failures.append(f"rejected_rows={rejected_count} exceeds {args.max_rejected_rows}")
    if conflicts > args.max_conflicts:
        failures.append(f"label_conflicts={conflicts} exceeds {args.max_conflicts}")
    if accepted < args.min_accepted_rows:
        failures.append(f"accepted_rows={accepted} below {args.min_accepted_rows}")
    if split_counts["validation"] < args.min_validation_rows:
        failures.append(f"validation_rows={split_counts['validation']} below {args.min_validation_rows}")
    clipping_fraction = clipped / accepted if accepted else 0.0
    if args.max_clipping_fraction is not None and clipping_fraction > args.max_clipping_fraction:
        failures.append(f"clipping_fraction={clipping_fraction:.6f} exceeds {args.max_clipping_fraction:.6f}")
    raw_mean = raw_sum / accepted if accepted else 0.0
    if args.max_abs_raw_mean_pawns is not None and abs(raw_mean) > args.max_abs_raw_mean_pawns:
        failures.append(f"abs_raw_mean_pawns={abs(raw_mean):.6f} exceeds {args.max_abs_raw_mean_pawns:.6f}")
    stm_imbalance = abs(stm["w"] - stm["b"]) / accepted if accepted else 0.0
    if args.max_stm_imbalance is not None and stm_imbalance > args.max_stm_imbalance:
        failures.append(f"side_to_move_imbalance={stm_imbalance:.6f} exceeds {args.max_stm_imbalance:.6f}")
    if args.require_provenance and missing_provenance:
        failures.append("missing provenance fields: " + ", ".join(missing_provenance))

    material_variance = material_sum_sq / accepted - (material_sum / accepted) ** 2 if accepted else 0.0
    raw_variance = raw_sum_sq / accepted - raw_mean ** 2 if accepted else 0.0
    covariance = material_label_sum / accepted - (material_sum / accepted) * raw_mean if accepted else 0.0
    correlation_denominator = math.sqrt(max(0.0, material_variance) * max(0.0, raw_variance))
    material_label_correlation = covariance / correlation_denominator if correlation_denominator else None
    report: dict[str, object] = {
        "audit_schema_version": 1,
        "data_contract_version": contract.DATA_CONTRACT_VERSION,
        "contract": {
            "csv_header": contract.CSV_HEADER, "raw_label_unit": contract.LABEL_UNIT,
            "label_pov": contract.LABEL_POV, "validation_hash": contract.SPLIT_HASH_NAME,
        },
        "status": "pass" if not failures else "fail",
        "failures": failures,
        "source_files": source_files,
        "provenance": provenance,
        "missing_provenance_fields": missing_provenance,
        "rows": {"total": total, "accepted": accepted, "rejected": rejected_count, "clipped": clipped},
        "fractions": {
            "accepted": accepted / total if total else 0.0,
            "clipped_of_accepted": clipping_fraction,
            "validation_of_accepted": split_counts["validation"] / accepted if accepted else 0.0,
        },
        "rejected_by_reason": dict(sorted(rejected.items())),
        "rejected_samples": rejected_samples,
        "duplicates": asdict(tracker.stats),
        "raw_pawns": {
            **raw_sample.summary(), "mean": raw_mean if accepted else None,
            "stddev": math.sqrt(variance) if accepted else None, "histogram": dict(raw_hist),
        },
        "normalized_target": {**target_sample.summary(), "histogram": dict(target_hist)},
        "side_to_move": dict(stm),
        "label_by_side_to_move": {
            side: {
                "rows": stm[side],
                "mean_raw_pawns": stm_raw_sum[side] / stm[side] if stm[side] else None,
                **dict(stm_label_sign[side]),
            }
            for side in ("w", "b")
        },
        "side_to_move_imbalance": stm_imbalance,
        "white_material_advantage_label_correlation": material_label_correlation,
        "piece_counts": dict(piece_counts),
        "material_histogram": dict(sorted(material_hist.items(), key=lambda item: int(item[0]))),
        "split_rows": dict(split_counts),
        "settings": {
            "label_mode": args.label_mode, "clip_cp": args.clip_cp,
            "label_pawn_scale": args.label_pawn_scale, "clip_pawns": args.clip_pawns,
            "validation_permille": args.validation_permille,
            "augment_horizontal_flip": args.augment_horizontal_flip,
            "conflict_policy": ("full_fen_spread_gte_100cp" if corrected is not None
                                else "first_label_and_symmetries"),
            "conflict_tolerance_pawns": args.conflict_tolerance_pawns if corrected is None else None,
            "max_rows": args.max_rows,
            "thresholds": {
                "max_rejected_rows": args.max_rejected_rows,
                "max_conflicts": args.max_conflicts,
                "min_accepted_rows": args.min_accepted_rows,
                "min_validation_rows": args.min_validation_rows,
                "max_clipping_fraction": args.max_clipping_fraction,
                "max_abs_raw_mean_pawns": args.max_abs_raw_mean_pawns,
                "max_stm_imbalance": args.max_stm_imbalance,
            },
        },
        "performance": {"seconds": elapsed, "source_rows_per_second": total / elapsed if elapsed else 0.0},
    }
    return report, not failures


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, help="CSV files or directories")
    parser.add_argument("--report", required=True, help="output JSON report")
    parser.add_argument("--provenance", help="source provenance JSON")
    parser.add_argument("--require-provenance", action="store_true")
    parser.add_argument("--label-mode", choices=("cp_clip", "pawn_linear"), default="cp_clip")
    parser.add_argument("--clip-cp", type=float, default=3000.0)
    parser.add_argument("--label-pawn-scale", type=float, default=30.0)
    parser.add_argument("--clip-pawns", type=float, default=30.0)
    parser.add_argument("--validation-permille", type=int, default=100)
    parser.add_argument("--augment-horizontal-flip", action="store_true")
    parser.add_argument("--conflict-tolerance-pawns", type=float, default=0.01)
    parser.add_argument("--duplicate-memory-rows", type=int, default=2_000_000)
    parser.add_argument("--duplicate-db", help="optional SQLite path for complete large-dataset tracking")
    parser.add_argument("--sample-rows", type=int, default=100_000)
    parser.add_argument("--rejected-samples", type=int, default=20)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--max-rejected-rows", type=int, default=0)
    parser.add_argument("--max-conflicts", type=int, default=0)
    parser.add_argument("--min-accepted-rows", type=int, default=1)
    parser.add_argument("--min-validation-rows", type=int, default=1)
    parser.add_argument("--max-clipping-fraction", type=float)
    parser.add_argument("--max-abs-raw-mean-pawns", type=float)
    parser.add_argument("--max-stm-imbalance", type=float,
                        help="maximum abs(white-to-move rows - black-to-move rows) / accepted rows")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not 0 <= args.validation_permille <= 1000:
        raise ValueError("--validation-permille must be in 0..1000")
    if args.clip_cp <= 0 or args.label_pawn_scale <= 0 or args.clip_pawns <= 0:
        raise ValueError("label scales and clipping limits must be positive")
    if args.duplicate_memory_rows < 1 or args.sample_rows < 1:
        raise ValueError("tracking and sample row counts must be positive")
    if args.min_accepted_rows < 0 or args.min_validation_rows < 0:
        raise ValueError("minimum row thresholds may not be negative")
    for name in ("max_clipping_fraction", "max_stm_imbalance"):
        value = getattr(args, name)
        if value is not None and not 0.0 <= value <= 1.0:
            raise ValueError(f"--{name.replace('_', '-')} must be in 0..1")
    report, passed = audit(args)
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"audit {report['status']}: rows={report['rows']} report={path}")
    for failure in report["failures"]:
        print(f"error: {failure}", file=sys.stderr)
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
