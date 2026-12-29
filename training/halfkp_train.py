#!/usr/bin/env python3
"""HalfKP neural-eval training workflow for ShakeyBot.

FEN piece placement -> two HalfKP sparse feature lists -> white-POV score.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import sys
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    from training import dataset_contract as contract
except ImportError:
    import dataset_contract as contract


FEATURE_COUNT = 64 * 64 * 5 * 2
MAX_ACTIVE = 30
HEAD_COUNT = 4
HEAD_MAPPING = "pieces-8-v1"
HEAD_HEADER = "SHAKEYBOT_HALFKP_WP_HEADS_V1"
HEAD_QUANT_HEADER = "SHAKEYBOT_HALFKP_WP_HEADS_QUANT_V1"
PERSPECTIVE_COUNT = 2
WHITE_PERSPECTIVE = 0
BLACK_PERSPECTIVE = 1
DEFAULT_HIDDEN_SIZE = 192
OUTPUT_SCALE_CP = 1200.0
DEFAULT_LABEL_MODE = "cp_clip"
DEFAULT_LABEL_PAWN_SCALE = 30.0
DEFAULT_SHARD_ROWS = 200_000
MATERIAL_BUCKET_NAMES = ("pawn_only", "very_low", "low", "medium", "late_mid", "high")
MATERIAL_VALUES_BY_HALFKP_PIECE_TYPE = np.asarray([0, 3, 3, 5, 9], dtype=np.int16)

PIECE_TO_FEATURE = {
    "P": (0, 0),
    "N": (0, 1),
    "B": (0, 2),
    "R": (0, 3),
    "Q": (0, 4),
    "K": (0, 5),
    "p": (1, 0),
    "n": (1, 1),
    "b": (1, 2),
    "r": (1, 3),
    "q": (1, 4),
    "k": (1, 5),
}

PIECE_COLOR_FLIP = str.maketrans("PNBRQKpnbrqk", "pnbrqkPNBRQK")
CASTLING_COLOR_FLIP = {
    "K": "k",
    "Q": "q",
    "k": "K",
    "q": "Q",
}
CASTLING_ORDER = "KQkq"
FILE_HORIZONTAL_FLIP = str.maketrans("abcdefgh", "hgfedcba")


def mirror_square_vertical(square: int) -> int:
    return square ^ 56


def halfkp_index(king_square: int, piece_square: int, piece_type: int, relative_color: int) -> int:
    if not 0 <= king_square < 64:
        raise ValueError(f"invalid king square: {king_square}")
    if not 0 <= piece_square < 64:
        raise ValueError(f"invalid piece square: {piece_square}")
    if not 0 <= piece_type < 5:
        raise ValueError(f"HalfKP excludes kings; got piece_type={piece_type}")
    if relative_color not in (0, 1):
        raise ValueError(f"invalid relative color: {relative_color}")
    return piece_square + ((piece_type * 2 + relative_color) + king_square * 10) * 64


def encode_fen_halfkp(fen: str) -> tuple[np.ndarray, np.ndarray, int]:
    parts = fen.split()
    if len(parts) < 2:
        raise ValueError(f"invalid FEN: {fen!r}")
    placement = parts[0]
    if parts[1] not in ("w", "b"):
        raise ValueError(f"invalid side-to-move in FEN: {fen!r}")
    ranks = placement.split("/")
    if len(ranks) != 8:
        raise ValueError(f"invalid FEN placement: {fen!r}")

    pieces: list[tuple[int, int, int]] = []
    king_squares = [-1, -1]
    for fen_rank, rank_text in enumerate(ranks):
        rank = 7 - fen_rank
        file_ = 0
        for ch in rank_text:
            if ch.isdigit():
                file_ += int(ch)
                continue
            if ch not in PIECE_TO_FEATURE:
                raise ValueError(f"invalid FEN piece {ch!r}: {fen!r}")
            if file_ >= 8:
                raise ValueError(f"invalid FEN rank width: {fen!r}")
            color, piece_type = PIECE_TO_FEATURE[ch]
            square = rank * 8 + file_
            if piece_type == 5:
                king_squares[color] = square
            else:
                pieces.append((color, piece_type, square))
            file_ += 1
        if file_ != 8:
            raise ValueError(f"invalid FEN rank width: {fen!r}")

    if king_squares[0] < 0 or king_squares[1] < 0:
        raise ValueError(f"HalfKP requires both kings: {fen!r}")
    if len(pieces) > MAX_ACTIVE:
        raise ValueError(f"too many non-king active pieces ({len(pieces)}): {fen!r}")

    out_indices = np.zeros((PERSPECTIVE_COUNT, MAX_ACTIVE), dtype=np.uint16)
    out_mask = np.zeros((PERSPECTIVE_COUNT, MAX_ACTIVE), dtype=np.bool_)

    for perspective in (WHITE_PERSPECTIVE, BLACK_PERSPECTIVE):
        perspective_indices: list[int] = []
        if perspective == WHITE_PERSPECTIVE:
            king_square = king_squares[0]
            for color, piece_type, square in pieces:
                perspective_indices.append(halfkp_index(king_square, square, piece_type, 0 if color == 0 else 1))
        else:
            king_square = mirror_square_vertical(king_squares[1])
            for color, piece_type, square in pieces:
                perspective_indices.append(
                    halfkp_index(
                        king_square,
                        mirror_square_vertical(square),
                        piece_type,
                        0 if color == 1 else 1,
                    )
                )
        perspective_indices.sort()
        out_indices[perspective, : len(perspective_indices)] = np.asarray(perspective_indices, dtype=np.uint16)
        out_mask[perspective, : len(perspective_indices)] = True

    stm = 1 if parts[1] == "w" else 0
    return out_indices, out_mask, stm


def material_bucket_indices_from_halfkp_batch(indices: np.ndarray, mask: np.ndarray) -> np.ndarray:
    # One perspective contains every non-king piece once. Recover piece_type from HalfKP feature.
    white_indices = np.asarray(indices, dtype=np.uint16)[:, WHITE_PERSPECTIVE, :]
    white_mask = np.asarray(mask, dtype=np.bool_)[:, WHITE_PERSPECTIVE, :]
    piece_types = ((white_indices // 64) % 10) // 2
    material = (MATERIAL_VALUES_BY_HALFKP_PIECE_TYPE[piece_types] * white_mask.astype(np.int16)).sum(axis=1)
    buckets = np.zeros(material.shape, dtype=np.uint8)
    buckets[(material >= 1) & (material <= 6)] = 1
    buckets[(material >= 7) & (material <= 14)] = 2
    buckets[(material >= 15) & (material <= 24)] = 3
    buckets[(material >= 25) & (material <= 34)] = 4
    buckets[material >= 35] = 5
    return buckets


def split_row(line: str) -> tuple[str, float]:
    return contract.parse_csv_row(line)


def board_split_key(fen: str) -> str:
    return fen.split()[0]


def flip_piece_placement_color_vertical(placement: str) -> str:
    ranks = placement.split("/")
    if len(ranks) != 8:
        raise ValueError(f"invalid FEN placement: {placement!r}")
    return "/".join(rank.translate(PIECE_COLOR_FLIP) for rank in reversed(ranks))


def flip_piece_placement_horizontal(placement: str) -> str:
    ranks = placement.split("/")
    if len(ranks) != 8:
        raise ValueError(f"invalid FEN placement: {placement!r}")
    flipped_ranks: list[str] = []
    for rank_text in ranks:
        width = 0
        for ch in rank_text:
            if ch.isdigit():
                width += int(ch)
            elif ch in PIECE_TO_FEATURE:
                width += 1
            else:
                raise ValueError(f"invalid FEN rank {rank_text!r} in {placement!r}")
        if width != 8:
            raise ValueError(f"invalid FEN rank width {rank_text!r} in {placement!r}")
        flipped_ranks.append(rank_text[::-1])
    return "/".join(flipped_ranks)


def flip_castling_rights_color(castling: str) -> str:
    if castling == "-":
        return "-"
    flipped = {CASTLING_COLOR_FLIP[ch] for ch in castling if ch in CASTLING_COLOR_FLIP}
    return "".join(ch for ch in CASTLING_ORDER if ch in flipped) or "-"


def flip_en_passant_square_vertical(square: str) -> str:
    if square == "-":
        return "-"
    if len(square) != 2 or square[0] not in "abcdefgh" or square[1] not in "12345678":
        raise ValueError(f"invalid en-passant square: {square!r}")
    return f"{square[0]}{9 - int(square[1])}"


def flip_en_passant_square_horizontal(square: str) -> str:
    if square == "-":
        return "-"
    if len(square) != 2 or square[0] not in "abcdefgh" or square[1] not in "12345678":
        raise ValueError(f"invalid en-passant square: {square!r}")
    return f"{square[0].translate(FILE_HORIZONTAL_FLIP)}{square[1]}"


def has_castling_rights(fen: str) -> bool:
    parts = fen.split()
    return len(parts) > 2 and parts[2] != "-"


def can_horizontal_flip_fen(fen: str) -> bool:
    return not has_castling_rights(fen)


def color_flip_fen_vertical(fen: str) -> str:
    return contract.color_flip_fen_vertical(fen)


def horizontal_flip_fen(fen: str) -> str:
    return contract.horizontal_flip_fen(fen)


def symmetry_canonical_split_key(fen: str, include_horizontal: bool = False) -> str:
    return contract.symmetry_canonical_split_key(fen, include_horizontal)


def is_validation_position(fen: str, validation_permille: int, include_horizontal: bool = False) -> bool:
    return contract.is_validation_position(fen, validation_permille, include_horizontal)


def label_output_scale_cp(label_mode: str, clip_cp: float, label_pawn_scale: float) -> float:
    if label_mode == "cp_clip":
        return clip_cp
    if label_mode == "pawn_linear":
        return label_pawn_scale * 100.0
    raise ValueError(f"unsupported label mode: {label_mode}")


def normalize_label(raw_pawns: float,
                    label_mode: str,
                    clip_cp: float,
                    label_pawn_scale: float,
                    clip_pawns: float) -> tuple[float, bool]:
    return contract.normalize_label(raw_pawns, label_mode, clip_cp, label_pawn_scale, clip_pawns)


class ShardWriter:
    def __init__(self, output_dir: Path, prefix: str, shard_rows: int) -> None:
        self.output_dir = output_dir
        self.prefix = prefix
        self.shard_rows = shard_rows
        self.count = 0
        self.shard_index = 0
        self.indices: list[np.ndarray] = []
        self.masks: list[np.ndarray] = []
        self.stms: list[int] = []
        self.targets: list[float] = []

    def add(self, indices: np.ndarray, mask: np.ndarray, stm: int, target: float) -> None:
        self.indices.append(indices)
        self.masks.append(mask)
        self.stms.append(stm)
        self.targets.append(target)
        self.count += 1
        if len(self.targets) >= self.shard_rows:
            self.flush()

    def flush(self) -> None:
        if not self.targets:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / f"{self.prefix}_{self.shard_index:04d}.npz"
        np.savez_compressed(
            path,
            indices=np.stack(self.indices).astype(np.uint16),
            mask=np.stack(self.masks).astype(np.bool_),
            stm=np.asarray(self.stms, dtype=np.int8),
            target_norm=np.asarray(self.targets, dtype=np.float32),
        )
        print(f"wrote {path} rows={len(self.targets)}")
        self.indices.clear()
        self.masks.clear()
        self.stms.clear()
        self.targets.clear()
        self.shard_index += 1


def iter_csv_files(input_paths: Iterable[str]) -> list[Path]:
    files: list[Path] = []
    for raw in input_paths:
        path = Path(raw)
        if path.is_dir():
            files.extend(sorted(path.glob("*.csv")))
        else:
            files.append(path)
    return files


def validate_preprocess_options(args: argparse.Namespace) -> None:
    if args.clip_cp <= 0.0:
        raise ValueError("--clip-cp must be positive")
    if args.label_pawn_scale <= 0.0:
        raise ValueError("--label-pawn-scale must be positive")
    if args.clip_pawns <= 0.0:
        raise ValueError("--clip-pawns must be positive")
    if args.label_mode == "pawn_linear" and args.clip_pawns > args.label_pawn_scale:
        raise ValueError("--clip-pawns must be less than or equal to --label-pawn-scale for pawn_linear")
    if not 0 <= args.validation_permille <= 1000:
        raise ValueError("--validation-permille must be in 0..1000")


def make_preprocess_stats(files: list[Path],
                          args: argparse.Namespace,
                          output_scale_cp: float,
                          mode: str) -> dict[str, object]:
    return {
        "files": [str(p) for p in files],
        "source_rows": 0,
        "rows": 0,
        "augmented_rows": 0,
        "train_rows": 0,
        "val_rows": 0,
        "raw_min": None,
        "raw_max": None,
        "clipped_rows": 0,
        "side_to_move": {},
        "active_counts": {},
        "label_mode": args.label_mode,
        "label_pawn_scale": args.label_pawn_scale,
        "clip_cp": args.clip_cp,
        "clip_pawns": args.clip_pawns,
        "output_scale_cp": output_scale_cp,
        "target_scale_cp": output_scale_cp,
        "feature_set": "HalfKP",
        "label_pov": "white",
        "raw_label_unit": contract.LABEL_UNIT,
        "data_contract_version": contract.DATA_CONTRACT_VERSION,
        "perspective_order": "white_black",
        "perspectives": PERSPECTIVE_COUNT,
        "max_active_per_perspective": MAX_ACTIVE,
        "validation_permille": args.validation_permille,
        "augment_color_flip": bool(args.augment_color_flip),
        "augment_horizontal_flip": bool(args.augment_horizontal_flip),
        "horizontal_flip_eligible_source_rows": 0,
        "horizontal_flip_skipped_castling_rows": 0,
        "horizontal_augmented_rows": 0,
        "color_horizontal_augmented_rows": 0,
        "split_key": "symmetry_canonical_piece_placement",
        "validation_hash": contract.SPLIT_HASH_NAME,
        "preprocess_mode": mode,
    }


def merge_preprocess_stats(total: dict[str, object], part: dict[str, object]) -> None:
    for key in (
        "source_rows",
        "rows",
        "augmented_rows",
        "train_rows",
        "val_rows",
        "clipped_rows",
        "horizontal_flip_eligible_source_rows",
        "horizontal_flip_skipped_castling_rows",
        "horizontal_augmented_rows",
        "color_horizontal_augmented_rows",
    ):
        total[key] = int(total.get(key, 0)) + int(part.get(key, 0))

    for key in ("raw_min", "raw_max"):
        value = part.get(key)
        if value is None:
            continue
        current = total.get(key)
        if current is None:
            total[key] = value
        elif key == "raw_min":
            total[key] = min(float(current), float(value))
        else:
            total[key] = max(float(current), float(value))

    for key in ("side_to_move", "active_counts"):
        merged = total[key]
        incoming = part.get(key, {})
        assert isinstance(merged, dict)
        assert isinstance(incoming, dict)
        for name, count in incoming.items():
            merged[str(name)] = int(merged.get(str(name), 0)) + int(count)

    for key, value in part.get("timing", {}).items():
        timing = total.setdefault("timing", {})
        assert isinstance(timing, dict)
        timing[key] = float(timing.get(key, 0.0)) + float(value)


def save_npz_shard(path: Path,
                   indices: list[np.ndarray],
                   masks: list[np.ndarray],
                   stms: list[int],
                   targets: list[float],
                   compression: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "indices": np.stack(indices).astype(np.uint16),
        "mask": np.stack(masks).astype(np.bool_),
        "stm": np.asarray(stms, dtype=np.int8),
        "target_norm": np.asarray(targets, dtype=np.float32),
    }
    if compression == "compressed":
        np.savez_compressed(tmp_path, **payload)
    elif compression == "none":
        np.savez(tmp_path, **payload)
    else:
        raise ValueError(f"unsupported compression mode: {compression}")

    actual_tmp = tmp_path
    if not actual_tmp.exists():
        npz_tmp = Path(str(tmp_path) + ".npz")
        if npz_tmp.exists():
            actual_tmp = npz_tmp
    replace_with_lock_retries(actual_tmp, path)


def replace_with_lock_retries(src: Path, dst: Path) -> None:
    """Replace dst with src, tolerating brief Windows antivirus/indexer locks."""
    last_exc: OSError | None = None
    deadline = time.monotonic() + 300.0
    attempt = 0
    while True:
        try:
            os.replace(src, dst)
            return
        except OSError as exc:
            last_exc = exc
            if not is_transient_windows_lock(exc):
                raise
            attempt += 1
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            delay = min(2.0, remaining)
            print(
                f"file replace locked; retry {attempt} in {delay:.1f}s "
                f"remaining={remaining:.1f}s src={src} dst={dst} error={exc}",
                flush=True,
            )
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def is_transient_windows_lock(exc: OSError) -> bool:
    return isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in (32, 33)


def make_empty_worker_timing() -> dict[str, float]:
    return {
        "worker_total_seconds": 0.0,
        "worker_encode_seconds": 0.0,
        "worker_save_seconds": 0.0,
    }


def iter_csv_row_chunks(files: list[Path],
                        max_rows: int,
                        chunk_rows: int) -> Iterable[tuple[int, list[tuple[str, float]]]]:
    chunk_id = 0
    source_rows = 0
    chunk: list[tuple[str, float]] = []
    for path in files:
        print(f"queue {path}")
        with path.open("r", encoding="utf-8", newline="") as f:
            header = f.readline().rstrip("\r\n")
            if header != contract.CSV_HEADER:
                raise ValueError(f"unexpected header in {path}: {header!r}")
            for row, line in enumerate(f, start=2):
                if max_rows and source_rows >= max_rows:
                    break
                try:
                    chunk.append(split_row(line))
                except ValueError as exc:
                    raise ValueError(f"{path}:{row}: {exc}") from exc
                source_rows += 1
                if len(chunk) >= chunk_rows:
                    yield chunk_id, chunk
                    chunk_id += 1
                    chunk = []
        if max_rows and source_rows >= max_rows:
            break
    if chunk:
        yield chunk_id, chunk


def process_preprocess_chunk(chunk_id: int,
                             rows: list[tuple[str, float]],
                             output_dir: str,
                             config: dict[str, object]) -> dict[str, object]:
    worker_started = time.perf_counter()
    out_dir = Path(output_dir)
    shard_rows = int(config["shard_rows"])
    compression = str(config["compression"])
    timing = make_empty_worker_timing()
    stats: dict[str, object] = {
        "source_rows": 0,
        "rows": 0,
        "augmented_rows": 0,
        "train_rows": 0,
        "val_rows": 0,
        "raw_min": None,
        "raw_max": None,
        "clipped_rows": 0,
        "side_to_move": {},
        "active_counts": {},
        "horizontal_flip_eligible_source_rows": 0,
        "horizontal_flip_skipped_castling_rows": 0,
        "horizontal_augmented_rows": 0,
        "color_horizontal_augmented_rows": 0,
    }
    buffers: dict[str, tuple[list[np.ndarray], list[np.ndarray], list[int], list[float], int]] = {
        "train": ([], [], [], [], 0),
        "val": ([], [], [], [], 0),
    }
    written: list[str] = []

    def flush(prefix: str) -> None:
        indices, masks, stms, targets, shard_index = buffers[prefix]
        if not targets:
            return
        path = out_dir / f"{prefix}_chunk_{chunk_id:06d}_{shard_index:03d}.npz"
        started = time.perf_counter()
        save_npz_shard(path, indices, masks, stms, targets, compression)
        timing["worker_save_seconds"] += time.perf_counter() - started
        written.append(str(path))
        buffers[prefix] = ([], [], [], [], shard_index + 1)

    def add_position(fen: str, raw_cp: float, is_augmented: bool) -> None:
        parts = fen.split()
        if len(parts) < 2:
            raise ValueError(f"invalid FEN: {fen!r}")
        side_counts = stats["side_to_move"]
        assert isinstance(side_counts, dict)
        side_counts[parts[1]] = int(side_counts.get(parts[1], 0)) + 1

        target_norm, clipped = normalize_label(
            raw_cp,
            str(config["label_mode"]),
            float(config["clip_cp"]),
            float(config["label_pawn_scale"]),
            float(config["clip_pawns"]),
        )
        if clipped:
            stats["clipped_rows"] = int(stats["clipped_rows"]) + 1

        raw_min = stats["raw_min"]
        raw_max = stats["raw_max"]
        stats["raw_min"] = raw_cp if raw_min is None else min(float(raw_min), raw_cp)
        stats["raw_max"] = raw_cp if raw_max is None else max(float(raw_max), raw_cp)

        indices, mask, stm = encode_fen_halfkp(fen)
        active = int(mask[WHITE_PERSPECTIVE].sum())
        active_counts = stats["active_counts"]
        assert isinstance(active_counts, dict)
        active_key = f"w{active}_b{int(mask[BLACK_PERSPECTIVE].sum())}"
        active_counts[active_key] = int(active_counts.get(active_key, 0)) + 1

        prefix = "val" if is_validation_position(
            fen,
            int(config["validation_permille"]),
            include_horizontal=bool(config["augment_horizontal_flip"]),
        ) else "train"
        out_indices, out_masks, out_stms, out_targets, shard_index = buffers[prefix]
        out_indices.append(indices)
        out_masks.append(mask)
        out_stms.append(stm)
        out_targets.append(target_norm)
        buffers[prefix] = (out_indices, out_masks, out_stms, out_targets, shard_index)
        if len(out_targets) >= shard_rows:
            flush(prefix)

        stats[f"{prefix}_rows"] = int(stats[f"{prefix}_rows"]) + 1
        stats["rows"] = int(stats["rows"]) + 1
        if is_augmented:
            stats["augmented_rows"] = int(stats["augmented_rows"]) + 1

    for fen, raw_cp in rows:
        started = time.perf_counter()
        try:
            stats["source_rows"] = int(stats["source_rows"]) + 1
            contract.validate_training_example(fen, raw_cp)
            add_position(fen, raw_cp, is_augmented=False)
            if bool(config["augment_color_flip"]):
                add_position(color_flip_fen_vertical(fen), -raw_cp, is_augmented=True)
            if bool(config["augment_horizontal_flip"]):
                if can_horizontal_flip_fen(fen):
                    stats["horizontal_flip_eligible_source_rows"] = (
                        int(stats["horizontal_flip_eligible_source_rows"]) + 1
                    )
                    horizontal_fen = horizontal_flip_fen(fen)
                    add_position(horizontal_fen, raw_cp, is_augmented=True)
                    stats["horizontal_augmented_rows"] = int(stats["horizontal_augmented_rows"]) + 1
                    if bool(config["augment_color_flip"]):
                        add_position(color_flip_fen_vertical(horizontal_fen), -raw_cp, is_augmented=True)
                        stats["color_horizontal_augmented_rows"] = (
                            int(stats["color_horizontal_augmented_rows"]) + 1
                        )
                else:
                    stats["horizontal_flip_skipped_castling_rows"] = (
                        int(stats["horizontal_flip_skipped_castling_rows"]) + 1
                    )
        finally:
            timing["worker_encode_seconds"] += time.perf_counter() - started

    flush("train")
    flush("val")
    timing["worker_total_seconds"] = time.perf_counter() - worker_started
    stats["chunk_id"] = chunk_id
    stats["timing"] = timing
    stats["written_files"] = written
    return stats


def command_preprocess_parallel(args: argparse.Namespace) -> int:
    command_started = time.perf_counter()
    files = iter_csv_files(args.input)
    if not files:
        print("no input CSV files found", file=sys.stderr)
        return 2
    validate_preprocess_options(args)
    if args.workers <= 0:
        raise ValueError("--workers must be positive")
    if args.chunk_rows <= 0:
        raise ValueError("--chunk-rows must be positive")
    if args.shard_rows <= 0:
        raise ValueError("--shard-rows must be positive")
    if args.max_rows < 0:
        raise ValueError("--max-rows must be zero or greater")

    output_dir = Path(args.output_dir)
    existing = list(output_dir.glob("train_*.npz")) + list(output_dir.glob("val_*.npz"))
    if existing or (output_dir / "manifest.json").exists():
        raise FileExistsError(f"parallel preprocess output dir must be empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_scale_cp = label_output_scale_cp(args.label_mode, args.clip_cp, args.label_pawn_scale)
    stats = make_preprocess_stats(files, args, output_scale_cp, mode="parallel")
    stats["parallel_workers"] = args.workers
    stats["chunk_rows"] = args.chunk_rows
    stats["max_rows"] = args.max_rows
    stats["compression"] = args.compression
    stats["max_in_flight"] = args.max_in_flight
    stats["timing"] = {
        "main_total_seconds": 0.0,
        "main_read_chunk_seconds": 0.0,
        "main_submit_seconds": 0.0,
        "main_wait_seconds": 0.0,
        "worker_total_seconds": 0.0,
        "worker_encode_seconds": 0.0,
        "worker_save_seconds": 0.0,
    }

    config = {
        "label_mode": args.label_mode,
        "clip_cp": args.clip_cp,
        "label_pawn_scale": args.label_pawn_scale,
        "clip_pawns": args.clip_pawns,
        "validation_permille": args.validation_permille,
        "augment_color_flip": bool(args.augment_color_flip),
        "augment_horizontal_flip": bool(args.augment_horizontal_flip),
        "shard_rows": args.shard_rows,
        "compression": args.compression,
    }

    max_in_flight = args.max_in_flight or max(args.workers * 2, 1)
    chunk_iter = iter(iter_csv_row_chunks(files, args.max_rows, args.chunk_rows))
    futures = {}
    submitted_all = False
    submitted = 0
    completed = 0

    def submit_more(executor: ProcessPoolExecutor) -> None:
        nonlocal submitted_all, submitted
        while not submitted_all and len(futures) < max_in_flight:
            try:
                read_started = time.perf_counter()
                chunk_id, chunk = next(chunk_iter)
                stats_timing = stats["timing"]
                assert isinstance(stats_timing, dict)
                stats_timing["main_read_chunk_seconds"] = (
                    float(stats_timing["main_read_chunk_seconds"]) + time.perf_counter() - read_started
                )
            except StopIteration:
                submitted_all = True
                break
            submit_started = time.perf_counter()
            future = executor.submit(process_preprocess_chunk, chunk_id, chunk, str(output_dir), config)
            stats_timing = stats["timing"]
            assert isinstance(stats_timing, dict)
            stats_timing["main_submit_seconds"] = (
                float(stats_timing["main_submit_seconds"]) + time.perf_counter() - submit_started
            )
            futures[future] = chunk_id
            submitted += 1

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        submit_more(executor)
        while futures:
            wait_started = time.perf_counter()
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            stats_timing = stats["timing"]
            assert isinstance(stats_timing, dict)
            stats_timing["main_wait_seconds"] = (
                float(stats_timing["main_wait_seconds"]) + time.perf_counter() - wait_started
            )
            for future in done:
                futures.pop(future)
                part = future.result()
                merge_preprocess_stats(stats, part)
                completed += 1
                written = part.get("written_files", [])
                elapsed = max(time.perf_counter() - command_started, 1e-9)
                total_rows = int(stats.get("rows", 0))
                source_rows = int(stats.get("source_rows", 0))
                augmented_rows = int(stats.get("augmented_rows", 0))
                print(
                    f"completed chunk {part.get('chunk_id')} "
                    f"source_rows={part.get('source_rows')} rows={part.get('rows')} "
                    f"files={len(written) if isinstance(written, list) else 0} "
                    f"({completed}/{submitted}) "
                    f"elapsed={elapsed:.1f}s "
                    f"total_rows={total_rows} augmented_rows={augmented_rows} "
                    f"rows/s={total_rows / elapsed:.1f} source_rows/s={source_rows / elapsed:.1f}"
                )
            submit_more(executor)

    stats_timing = stats["timing"]
    assert isinstance(stats_timing, dict)
    stats_timing["main_total_seconds"] = time.perf_counter() - command_started
    elapsed = max(float(stats_timing["main_total_seconds"]), 1e-9)
    stats["rows_per_second"] = int(stats.get("rows", 0)) / elapsed
    stats["source_rows_per_second"] = int(stats.get("source_rows", 0)) / elapsed
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {manifest_path}")
    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0


def command_preprocess(args: argparse.Namespace) -> int:
    files = iter_csv_files(args.input)
    if not files:
        print("no input CSV files found", file=sys.stderr)
        return 2
    validate_preprocess_options(args)

    output_dir = Path(args.output_dir)
    train_writer = ShardWriter(output_dir, "train", args.shard_rows)
    val_writer = ShardWriter(output_dir, "val", args.shard_rows)
    output_scale_cp = label_output_scale_cp(args.label_mode, args.clip_cp, args.label_pawn_scale)

    stats: dict[str, object] = {
        "files": [str(p) for p in files],
        "source_rows": 0,
        "rows": 0,
        "augmented_rows": 0,
        "train_rows": 0,
        "val_rows": 0,
        "raw_min": None,
        "raw_max": None,
        "clipped_rows": 0,
        "side_to_move": {},
        "active_counts": {},
        "label_mode": args.label_mode,
        "label_pawn_scale": args.label_pawn_scale,
        "clip_cp": args.clip_cp,
        "clip_pawns": args.clip_pawns,
        "output_scale_cp": output_scale_cp,
        "target_scale_cp": output_scale_cp,
        "feature_set": "HalfKP",
        "label_pov": "white",
        "raw_label_unit": contract.LABEL_UNIT,
        "data_contract_version": contract.DATA_CONTRACT_VERSION,
        "perspective_order": "white_black",
        "perspectives": PERSPECTIVE_COUNT,
        "max_active_per_perspective": MAX_ACTIVE,
        "validation_permille": args.validation_permille,
        "augment_color_flip": bool(args.augment_color_flip),
        "augment_horizontal_flip": bool(args.augment_horizontal_flip),
        "horizontal_flip_eligible_source_rows": 0,
        "horizontal_flip_skipped_castling_rows": 0,
        "horizontal_augmented_rows": 0,
        "color_horizontal_augmented_rows": 0,
        "split_key": "symmetry_canonical_piece_placement",
        "validation_hash": contract.SPLIT_HASH_NAME,
    }

    def add_position(fen: str, raw_cp: float, is_augmented: bool) -> None:
        parts = fen.split()
        if len(parts) < 2:
            raise ValueError(f"invalid FEN: {fen!r}")
        side_counts = stats["side_to_move"]
        assert isinstance(side_counts, dict)
        side_counts[parts[1]] = int(side_counts.get(parts[1], 0)) + 1

        target_norm, clipped = normalize_label(
            raw_cp,
            args.label_mode,
            args.clip_cp,
            args.label_pawn_scale,
            args.clip_pawns,
        )
        if clipped:
            stats["clipped_rows"] = int(stats["clipped_rows"]) + 1

        raw_min = stats["raw_min"]
        raw_max = stats["raw_max"]
        stats["raw_min"] = raw_cp if raw_min is None else min(float(raw_min), raw_cp)
        stats["raw_max"] = raw_cp if raw_max is None else max(float(raw_max), raw_cp)

        indices, mask, stm = encode_fen_halfkp(fen)
        active = int(mask[WHITE_PERSPECTIVE].sum())
        active_counts = stats["active_counts"]
        assert isinstance(active_counts, dict)
        active_key = f"w{active}_b{int(mask[BLACK_PERSPECTIVE].sum())}"
        active_counts[active_key] = int(active_counts.get(active_key, 0)) + 1

        if is_validation_position(fen, args.validation_permille, include_horizontal=args.augment_horizontal_flip):
            val_writer.add(indices, mask, stm, target_norm)
            stats["val_rows"] = int(stats["val_rows"]) + 1
        else:
            train_writer.add(indices, mask, stm, target_norm)
            stats["train_rows"] = int(stats["train_rows"]) + 1
        stats["rows"] = int(stats["rows"]) + 1
        if is_augmented:
            stats["augmented_rows"] = int(stats["augmented_rows"]) + 1

    for path in files:
        print(f"read {path}")
        with path.open("r", encoding="utf-8", newline="") as f:
            header = f.readline().rstrip("\r\n")
            if header != contract.CSV_HEADER:
                raise ValueError(f"unexpected header in {path}: {header!r}")
            for row, line in enumerate(f, start=2):
                fen, raw_cp = split_row(line)
                stats["source_rows"] = int(stats["source_rows"]) + 1
                try:
                    contract.validate_training_example(fen, raw_cp)
                    add_position(fen, raw_cp, is_augmented=False)
                    if args.augment_color_flip:
                        add_position(color_flip_fen_vertical(fen), -raw_cp, is_augmented=True)
                    if args.augment_horizontal_flip:
                        if can_horizontal_flip_fen(fen):
                            stats["horizontal_flip_eligible_source_rows"] = (
                                int(stats["horizontal_flip_eligible_source_rows"]) + 1
                            )
                            horizontal_fen = horizontal_flip_fen(fen)
                            add_position(horizontal_fen, raw_cp, is_augmented=True)
                            stats["horizontal_augmented_rows"] = int(stats["horizontal_augmented_rows"]) + 1
                            if args.augment_color_flip:
                                add_position(color_flip_fen_vertical(horizontal_fen), -raw_cp, is_augmented=True)
                                stats["color_horizontal_augmented_rows"] = (
                                    int(stats["color_horizontal_augmented_rows"]) + 1
                                )
                        else:
                            stats["horizontal_flip_skipped_castling_rows"] = (
                                int(stats["horizontal_flip_skipped_castling_rows"]) + 1
                            )
                except ValueError as exc:
                    raise ValueError(f"{path}:{row}: {exc}") from exc

    train_writer.flush()
    val_writer.flush()
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {manifest_path}")
    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0


def load_shard(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(path)
    indices = data["indices"]
    mask = data["mask"]
    stm = data["stm"]
    target = data["target_norm"]
    expected_shape_tail = (PERSPECTIVE_COUNT, MAX_ACTIVE)
    if indices.ndim != 3 or indices.shape[1:] != expected_shape_tail:
        raise ValueError(
            f"{path} is not a HalfKP shard: expected indices shape [N,{PERSPECTIVE_COUNT},{MAX_ACTIVE}], "
            f"got {indices.shape}. This usually means SHARD_DIR points at Simple768 shards."
        )
    if mask.shape != indices.shape:
        raise ValueError(f"{path} has mismatched mask shape: indices={indices.shape} mask={mask.shape}")
    if stm.ndim != 1 or stm.shape[0] != indices.shape[0]:
        raise ValueError(f"{path} has mismatched stm shape: indices={indices.shape} stm={stm.shape}")
    if target.ndim != 1 or target.shape[0] != indices.shape[0]:
        raise ValueError(f"{path} has mismatched target shape: indices={indices.shape} target={target.shape}")
    return indices, mask, stm, target


def load_validation(shard_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    shards = sorted(shard_dir.glob("val_*.npz"))
    if not shards:
        raise FileNotFoundError(f"no validation shards found in {shard_dir}")
    indices, masks, stms, targets = [], [], [], []
    for shard in shards:
        i, m, s, t = load_shard(shard)
        indices.append(i)
        masks.append(m)
        stms.append(s)
        targets.append(t)
    return np.concatenate(indices), np.concatenate(masks), np.concatenate(stms), np.concatenate(targets)


def prefetch_batches_to_device(jax_module, batches: Iterable[tuple[np.ndarray, ...]], depth: int):
    if depth <= 0:
        for batch in batches:
            yield tuple(jax_module.device_put(array) for array in batch)
        return

    iterator = iter(batches)
    queue: deque[tuple[object, ...]] = deque()

    def enqueue() -> bool:
        try:
            batch = next(iterator)
        except StopIteration:
            return False
        queue.append(tuple(jax_module.device_put(array) for array in batch))
        return True

    for _ in range(depth):
        if not enqueue():
            break

    while queue:
        batch = queue.popleft()
        enqueue()
        yield batch


def parse_lr_step_epochs(raw: str) -> tuple[int, ...]:
    if not raw.strip():
        return ()
    epochs: list[int] = []
    for part in raw.split(","):
        value = int(part.strip())
        if value <= 0:
            raise ValueError("--lr-step-epochs values must be positive")
        epochs.append(value)
    return tuple(sorted(set(epochs)))


def checkpoint_bytes(obj: object) -> np.ndarray:
    return np.frombuffer(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL), dtype=np.uint8)


def checkpoint_loads(array: np.ndarray) -> object:
    return pickle.loads(array.tobytes())


def bucket_stats_from_sums(abs_sums: np.ndarray, counts: np.ndarray) -> dict[str, dict[str, float | int | None]]:
    out: dict[str, dict[str, float | int | None]] = {}
    for i, name in enumerate(MATERIAL_BUCKET_NAMES):
        rows = int(counts[i])
        out[name] = {
            "rows": rows,
            "mae_cp": (float(abs_sums[i]) / rows) if rows else None,
        }
    return out


def format_bucket_mae(bucket_stats: dict[str, dict[str, float | int | None]]) -> str:
    parts: list[str] = []
    for name in MATERIAL_BUCKET_NAMES:
        stat = bucket_stats.get(name, {})
        rows = int(stat.get("rows", 0) or 0)
        mae = stat.get("mae_cp")
        if rows and mae is not None:
            parts.append(f"{name}={float(mae):.2f}({rows})")
        else:
            parts.append(f"{name}=none(0)")
    return " ".join(parts)


def print_bucket_row_warnings(bucket_stats: dict[str, dict[str, float | int | None]], split_name: str) -> None:
    for name in MATERIAL_BUCKET_NAMES:
        rows = int(bucket_stats.get(name, {}).get("rows", 0) or 0)
        if rows == 0:
            print(f"warning: {split_name} bucket {name} has zero rows", flush=True)
        elif rows < 1000:
            print(f"warning: {split_name} bucket {name} has low rows={rows}", flush=True)


def load_shard_manifest(shard_dir: Path) -> dict[str, object]:
    path = shard_dir / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"required shard manifest does not exist: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "data_contract_version": contract.DATA_CONTRACT_VERSION,
        "feature_set": "HalfKP",
        "raw_label_unit": contract.LABEL_UNIT,
        "label_pov": contract.LABEL_POV,
        "validation_hash": contract.SPLIT_HASH_NAME,
    }
    for key, expected in required.items():
        if manifest.get(key) != expected:
            raise ValueError(f"incompatible shard manifest {path}: {key}={manifest.get(key)!r}, expected {expected!r}")
    if "output_scale_cp" not in manifest or "label_mode" not in manifest:
        raise ValueError(f"incomplete target metadata in shard manifest: {path}")
    return manifest


def piece_counts(mask: np.ndarray) -> np.ndarray:
    """Count each non-king once. HalfKP contains no king features."""
    if mask.ndim != 3 or mask.shape[1:] != (2, MAX_ACTIVE) or not np.all((mask == 0) | (mask == 1)):
        raise ValueError("invalid HalfKP masks")
    counts = mask.sum(axis=2, dtype=np.int32)
    if not np.array_equal(counts[:, 0], counts[:, 1]):
        raise ValueError("HalfKP perspective counts disagree")
    return counts[:, 0] + 2


def material_head_indices(mask: np.ndarray) -> np.ndarray:
    return (piece_counts(mask) - 1) // 8


def layer_sizes_from_params(params: dict[str, np.ndarray]) -> tuple[int, int, int]:
    w1 = np.asarray(params["w1"])
    b1 = np.asarray(params["b1"])
    w2 = np.asarray(params["w2"])
    if w1.ndim != 2 or w1.shape[0] != FEATURE_COUNT:
        raise ValueError(f"unexpected w1 shape: {w1.shape}")
    hidden_size = int(w1.shape[1])
    if b1.shape != (hidden_size,):
        raise ValueError(f"unexpected model shape: w1={w1.shape} b1={b1.shape}")
    if "w3" not in params:
        if w2.ndim == 2:
            if (not 1 <= hidden_size <= 512 or w2.shape != (HEAD_COUNT, 2 * hidden_size)
                    or np.shape(params.get("b2")) != (HEAD_COUNT,)):
                raise ValueError("invalid HalfKP material heads")
        elif w2.shape != (PERSPECTIVE_COUNT * hidden_size,):
            raise ValueError(f"unexpected model shape: w1={w1.shape} b1={b1.shape} w2={w2.shape}")
        return hidden_size, 0, 0

    b2 = np.asarray(params["b2"])
    w3 = np.asarray(params["w3"])
    b3 = np.asarray(params["b3"])
    expected_input = PERSPECTIVE_COUNT * hidden_size
    if w2.ndim != 2 or w2.shape[0] != expected_input:
        raise ValueError(f"unexpected model shape: w1={w1.shape} b1={b1.shape} w2={w2.shape}")
    layer2_size = int(w2.shape[1])
    if layer2_size <= 0 or b2.shape != (layer2_size,):
        raise ValueError(f"unexpected 2L model shape: w2={w2.shape} b2={b2.shape}")
    if "w4" not in params:
        if w3.shape != (layer2_size,) or b3.shape != ():
            raise ValueError(
                f"unexpected 2L model shape: w2={w2.shape} b2={b2.shape} w3={w3.shape} b3={b3.shape}"
            )
        return hidden_size, layer2_size, 0

    w4 = np.asarray(params["w4"])
    b4 = np.asarray(params["b4"])
    if w3.ndim != 2 or w3.shape[0] != layer2_size:
        raise ValueError(f"unexpected 3L model shape: w3={w3.shape}")
    layer3_size = int(w3.shape[1])
    if layer3_size <= 0 or b3.shape != (layer3_size,) or w4.shape != (layer3_size,) or b4.shape != ():
        raise ValueError(
            f"unexpected 3L model shape: w3={w3.shape} b3={b3.shape} w4={w4.shape} b4={b4.shape}"
        )
    return hidden_size, layer2_size, layer3_size


def hidden_size_from_params(params: dict[str, np.ndarray]) -> int:
    return layer_sizes_from_params(params)[0]


def export_model(params: dict[str, np.ndarray], output_path: Path, output_scale_cp: float = OUTPUT_SCALE_CP) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    w1 = np.asarray(params["w1"], dtype=np.float32)
    b1 = np.asarray(params["b1"], dtype=np.float32)
    w2 = np.asarray(params["w2"], dtype=np.float32)
    b2 = np.asarray(params["b2"], dtype=np.float32)
    has_layer2 = "w3" in params
    has_layer3 = "w4" in params
    if has_layer3 and not has_layer2:
        raise ValueError("3L model requires w3/b3 and w4/b4")
    if has_layer2:
        w3 = np.asarray(params["w3"], dtype=np.float32)
        b3 = np.asarray(params["b3"], dtype=np.float32)
        if has_layer3:
            w4 = np.asarray(params["w4"], dtype=np.float32)
            b4 = np.asarray(params["b4"], dtype=np.float32)
            hidden_size, layer2_size, layer3_size = layer_sizes_from_params(
                {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "w3": w3, "b3": b3, "w4": w4, "b4": b4}
            )
        else:
            w4 = np.asarray([], dtype=np.float32)
            b4 = np.asarray(0.0, dtype=np.float32)
            hidden_size, layer2_size, layer3_size = layer_sizes_from_params(
                {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "w3": w3, "b3": b3}
            )
    else:
        w3 = np.asarray([], dtype=np.float32)
        b3 = np.asarray(0.0, dtype=np.float32)
        w4 = np.asarray([], dtype=np.float32)
        b4 = np.asarray(0.0, dtype=np.float32)
        hidden_size, layer2_size, layer3_size = layer_sizes_from_params({"w1": w1, "b1": b1, "w2": w2, "b2": b2})
    with output_path.open("w", encoding="utf-8", newline="\n", buffering=1024*1024) as f:
        heads = not has_layer2 and w2.ndim == 2
        if heads:
            if output_scale_cp != OUTPUT_SCALE_CP:
                raise ValueError("material heads require output_scale_cp 1200")
            f.write(f"{HEAD_HEADER}\n{FEATURE_COUNT} {hidden_size} {HEAD_COUNT} {HEAD_MAPPING}\n")
        elif has_layer3:
            f.write("SHAKEYBOT_HALFKP_WP_3L_V1\n")
            f.write(f"{FEATURE_COUNT} {hidden_size} {layer2_size} {layer3_size}\n")
        elif has_layer2:
            f.write("SHAKEYBOT_HALFKP_WP_2L_V1\n")
            f.write(f"{FEATURE_COUNT} {hidden_size} {layer2_size}\n")
        else:
            f.write("SHAKEYBOT_HALFKP_WP_V1\n")
            f.write(f"{FEATURE_COUNT} {hidden_size}\n")
        f.write(f"output_scale_cp {output_scale_cp:.9g}\n")
        f.write("w1\n")
        for row in w1:
            f.write(" ".join(f"{float(x):.9g}" for x in row))
            f.write("\n")
        f.write("b1\n")
        f.write(" ".join(f"{float(x):.9g}" for x in b1))
        f.write("\n")
        f.write("w2\n")
        if has_layer2 or heads:
            for row in w2:
                f.write(" ".join(f"{float(x):.9g}" for x in row))
                f.write("\n")
        else:
            f.write(" ".join(f"{float(x):.9g}" for x in w2))
            f.write("\n")
        f.write("b2\n")
        if heads:
            f.write(" ".join(f"{float(x):.9g}" for x in b2) + "\n")
        elif has_layer2:
            f.write(" ".join(f"{float(x):.9g}" for x in b2))
            f.write("\n")
            f.write("w3\n")
            if has_layer3:
                for row in w3:
                    f.write(" ".join(f"{float(x):.9g}" for x in row))
                    f.write("\n")
            else:
                f.write(" ".join(f"{float(x):.9g}" for x in w3))
                f.write("\n")
            f.write("b3\n")
            if has_layer3:
                f.write(" ".join(f"{float(x):.9g}" for x in b3))
                f.write("\n")
                f.write("w4\n")
                f.write(" ".join(f"{float(x):.9g}" for x in w4))
                f.write("\n")
                f.write("b4\n")
                f.write(f"{float(b4):.9g}\n")
            else:
                f.write(f"{float(b3):.9g}\n")
        else:
            f.write(f"{float(b2):.9g}\n")


def load_exported_model(path: Path) -> dict[str, np.ndarray | float]:
    tokens = path.read_text(encoding="utf-8").split()
    pos = 0

    def take() -> str:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError(f"unexpected end of model file: {path}")
        token = tokens[pos]
        pos += 1
        return token

    header = take()
    heads = header == HEAD_HEADER
    if header not in (HEAD_HEADER, "SHAKEYBOT_HALFKP_WP_V1", "SHAKEYBOT_HALFKP_WP_2L_V1", "SHAKEYBOT_HALFKP_WP_3L_V1"):
        raise ValueError("bad model header")
    has_layer2 = header in ("SHAKEYBOT_HALFKP_WP_2L_V1", "SHAKEYBOT_HALFKP_WP_3L_V1")
    has_layer3 = header == "SHAKEYBOT_HALFKP_WP_3L_V1"
    features = int(take())
    hidden = int(take())
    if heads and (hidden > 512 or int(take()) != HEAD_COUNT or take() != HEAD_MAPPING):
        raise ValueError("invalid HalfKP material head dimensions or mapping")
    layer2 = int(take()) if has_layer2 else 0
    layer3 = int(take()) if has_layer3 else 0
    if features != FEATURE_COUNT or hidden <= 0 or layer2 < 0 or layer3 < 0:
        raise ValueError(f"unsupported model dims: {features} {hidden} {layer2} {layer3}")
    if take() != "output_scale_cp":
        raise ValueError("missing output_scale_cp")
    output_scale_cp = float(take())
    if heads and output_scale_cp != OUTPUT_SCALE_CP:
        raise ValueError("invalid HalfKP material head scale")
    if take() != "w1":
        raise ValueError("missing w1")
    w1 = np.asarray([float(take()) for _ in range(FEATURE_COUNT * hidden)], dtype=np.float32)
    w1 = w1.reshape((FEATURE_COUNT, hidden))
    if take() != "b1":
        raise ValueError("missing b1")
    b1 = np.asarray([float(take()) for _ in range(hidden)], dtype=np.float32)
    if take() != "w2":
        raise ValueError("missing w2")
    w2_count = PERSPECTIVE_COUNT * hidden * (layer2 if has_layer2 else HEAD_COUNT if heads else 1)
    w2 = np.asarray([float(take()) for _ in range(w2_count)], dtype=np.float32)
    if has_layer2:
        w2 = w2.reshape((PERSPECTIVE_COUNT * hidden, layer2))
    if take() != "b2":
        raise ValueError("missing b2")
    if has_layer2:
        b2 = np.asarray([float(take()) for _ in range(layer2)], dtype=np.float32)
        if take() != "w3":
            raise ValueError("missing w3")
        w3_count = layer2 * layer3 if has_layer3 else layer2
        w3 = np.asarray([float(take()) for _ in range(w3_count)], dtype=np.float32)
        if has_layer3:
            w3 = w3.reshape((layer2, layer3))
        if take() != "b3":
            raise ValueError("missing b3")
        if has_layer3:
            b3 = np.asarray([float(take()) for _ in range(layer3)], dtype=np.float32)
            if take() != "w4":
                raise ValueError("missing w4")
            w4 = np.asarray([float(take()) for _ in range(layer3)], dtype=np.float32)
            if take() != "b4":
                raise ValueError("missing b4")
            b4 = np.float32(float(take()))
            if pos != len(tokens):
                raise ValueError("extra tokens after b4")
            return {
                "w1": w1,
                "b1": b1,
                "w2": w2,
                "b2": b2,
                "w3": w3,
                "b3": b3,
                "w4": w4,
                "b4": b4,
                "output_scale_cp": output_scale_cp,
            }
        b3 = np.float32(float(take()))
        if pos != len(tokens):
            raise ValueError("extra tokens after b3")
        return {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "w3": w3, "b3": b3, "output_scale_cp": output_scale_cp}
    if heads:
        w2 = w2.reshape(HEAD_COUNT, 2 * hidden)
        b2 = np.asarray([float(take()) for _ in range(HEAD_COUNT)], dtype=np.float32)
    else:
        b2 = float(take())
    if pos != len(tokens):
        raise ValueError("extra tokens after b2")
    return {"w1": w1, "b1": b1, "w2": w2, "b2": np.float32(b2), "output_scale_cp": output_scale_cp}


def auto_i16_scale(values: np.ndarray, cap: int) -> int:
    max_abs = float(np.max(np.abs(values))) if values.size else 0.0
    if max_abs <= 0.0:
        return cap
    return max(1, min(cap, int(math.floor(32767.0 / max_abs))))


def parse_quant_scale(value: str, values: np.ndarray, cap: int, name: str) -> int:
    if value == "auto":
        return auto_i16_scale(values, cap)
    scale = int(value)
    if scale <= 0:
        raise ValueError(f"{name} must be positive")
    max_abs = float(np.max(np.abs(values))) if values.size else 0.0
    if max_abs * scale > 32767.0:
        raise ValueError(f"{name}={scale} would overflow int16 for max abs {max_abs:.9g}")
    return scale


def quantize_exported_model(model: dict[str, np.ndarray | float],
                            activation_scale: int,
                            output_weight_scale: int,
                            layer2_weight_scale: int | None = None,
                            layer3_weight_scale: int | None = None) -> dict[str, np.ndarray | int | float]:
    w1 = np.asarray(model["w1"], dtype=np.float32)
    b1 = np.asarray(model["b1"], dtype=np.float32)
    w2 = np.asarray(model["w2"], dtype=np.float32)
    b2 = np.asarray(model["b2"], dtype=np.float32)
    output_scale_cp = float(model["output_scale_cp"])
    has_layer2 = "w3" in model
    has_layer3 = "w4" in model
    if has_layer2:
        w3 = np.asarray(model["w3"], dtype=np.float32)
        b3 = np.asarray(model["b3"], dtype=np.float32)
        if has_layer3:
            w4 = np.asarray(model["w4"], dtype=np.float32)
            b4 = np.asarray(model["b4"], dtype=np.float32)
            hidden_size, layer2_size, layer3_size = layer_sizes_from_params(
                {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "w3": w3, "b3": b3, "w4": w4, "b4": b4}
            )
        else:
            w4 = np.asarray([], dtype=np.float32)
            b4 = np.asarray(0.0, dtype=np.float32)
            hidden_size, layer2_size, layer3_size = layer_sizes_from_params(
                {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "w3": w3, "b3": b3}
            )
        if layer2_weight_scale is None:
            raise ValueError("layer2_weight_scale is required for 2L quantization")
        if has_layer3 and layer3_weight_scale is None:
            raise ValueError("layer3_weight_scale is required for 3L quantization")
    else:
        w3 = np.asarray([], dtype=np.float32)
        b3 = np.asarray(0.0, dtype=np.float32)
        w4 = np.asarray([], dtype=np.float32)
        b4 = np.asarray(0.0, dtype=np.float32)
        hidden_size, layer2_size, layer3_size = layer_sizes_from_params({"w1": w1, "b1": b1, "w2": w2, "b2": b2})

    heads = not has_layer2 and w2.ndim == 2
    if heads:
        if (output_scale_cp != OUTPUT_SCALE_CP or not 1 <= activation_scale <= 32768
                or not 1 <= output_weight_scale <= 32768):
            raise ValueError("invalid HalfKP material head scales")
        if not all(np.isfinite(a).all() for a in (w1, b1, w2, b2)):
            raise ValueError("nonfinite material head model")
        if (float(np.max(np.abs(w1))) * activation_scale > 32767
                or float(np.max(np.abs(w2))) * output_weight_scale > 32767):
            raise ValueError("material head weights exceed int16")
        b2_scaled = np.rint(b2.astype(np.float64) * activation_scale * output_weight_scale)
        if (np.max(np.abs(b1.astype(np.float64))) * activation_scale > 2**31 - 1 - MAX_ACTIVE * 32768
                or np.max(np.abs(b2_scaled)) >= 2**63 - 2 * hidden_size * activation_scale * 32768):
            raise ValueError("unsafe HalfKP bias")
    w1_q = np.rint(w1 * activation_scale).clip(-32768, 32767).astype(np.int16)
    b1_q = np.rint(b1 * activation_scale).astype(np.int32)
    if has_layer2:
        w2_q = np.rint(w2 * int(layer2_weight_scale)).clip(-32768, 32767).astype(np.int16)
        b2_q = np.rint(b2 * activation_scale * int(layer2_weight_scale)).astype(np.int64)
        if has_layer3:
            hidden2_scale = activation_scale * int(layer2_weight_scale)
            w3_q = np.rint(w3 * int(layer3_weight_scale)).clip(-32768, 32767).astype(np.int16)
            b3_q = np.rint(b3 * hidden2_scale * int(layer3_weight_scale)).astype(np.int64)
            w4_q = np.rint(w4 * output_weight_scale).clip(-32768, 32767).astype(np.int16)
            b4_q = np.int64(round(float(b4) * hidden2_scale * int(layer3_weight_scale) * output_weight_scale))
            return {
                "w1_q": w1_q,
                "b1_q": b1_q,
                "w2_q": w2_q,
                "b2_q": b2_q,
                "w3_q": w3_q,
                "b3_q": b3_q,
                "w4_q": w4_q,
                "b4_q": b4_q,
                "activation_scale": activation_scale,
                "layer2_weight_scale": int(layer2_weight_scale),
                "layer3_weight_scale": int(layer3_weight_scale),
                "output_weight_scale": output_weight_scale,
                "output_scale_cp": output_scale_cp,
                "hidden_size": hidden_size,
                "layer2_size": layer2_size,
                "layer3_size": layer3_size,
            }
        w3_q = np.rint(w3 * output_weight_scale).clip(-32768, 32767).astype(np.int16)
        b3_q = np.int64(round(float(b3) * activation_scale * int(layer2_weight_scale) * output_weight_scale))
        return {
            "w1_q": w1_q,
            "b1_q": b1_q,
            "w2_q": w2_q,
            "b2_q": b2_q,
            "w3_q": w3_q,
            "b3_q": b3_q,
            "activation_scale": activation_scale,
            "layer2_weight_scale": int(layer2_weight_scale),
            "output_weight_scale": output_weight_scale,
            "output_scale_cp": output_scale_cp,
            "hidden_size": hidden_size,
            "layer2_size": layer2_size,
            "layer3_size": 0,
        }
    w2_q = np.rint(w2 * output_weight_scale).clip(-32768, 32767).astype(np.int16)
    b2_q = (b2_scaled.astype(np.int64) if heads else
            np.int64(round(float(b2) * activation_scale * output_weight_scale)))
    return {
        "w1_q": w1_q,
        "b1_q": b1_q,
        "w2_q": w2_q,
        "b2_q": b2_q,
        "activation_scale": activation_scale,
        "output_weight_scale": output_weight_scale,
        "output_scale_cp": output_scale_cp,
        "hidden_size": hidden_size,
        "layer2_size": 0,
        "layer3_size": 0,
    }


def export_quantized_model(q: dict[str, np.ndarray | int | float], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    w1_q = np.asarray(q["w1_q"], dtype=np.int16)
    b1_q = np.asarray(q["b1_q"], dtype=np.int32)
    w2_q = np.asarray(q["w2_q"], dtype=np.int16)
    hidden_size = int(q["hidden_size"])
    layer2_size = int(q.get("layer2_size", 0))
    layer3_size = int(q.get("layer3_size", 0))
    with output_path.open("w", encoding="utf-8", newline="\n") as f:
        heads = not layer2_size and w2_q.ndim == 2
        if heads:
            if w2_q.shape != (HEAD_COUNT, 2 * hidden_size) or np.shape(q["b2_q"]) != (HEAD_COUNT,):
                raise ValueError("invalid quantised HalfKP material heads")
            f.write(f"{HEAD_QUANT_HEADER}\n{FEATURE_COUNT} {hidden_size} {HEAD_COUNT} {HEAD_MAPPING}\n")
        elif layer3_size > 0:
            f.write("SHAKEYBOT_HALFKP_WP_3L_QUANT_V1\n")
            f.write(f"{FEATURE_COUNT} {hidden_size} {layer2_size} {layer3_size}\n")
        elif layer2_size > 0:
            f.write("SHAKEYBOT_HALFKP_WP_2L_QUANT_V1\n")
            f.write(f"{FEATURE_COUNT} {hidden_size} {layer2_size}\n")
        else:
            f.write("SHAKEYBOT_HALFKP_WP_QUANT_V1\n")
            f.write(f"{FEATURE_COUNT} {hidden_size}\n")
        f.write(f"output_scale_cp {float(q['output_scale_cp']):.9g}\n")
        f.write(f"activation_scale {int(q['activation_scale'])}\n")
        if layer2_size > 0:
            f.write(f"layer2_weight_scale {int(q['layer2_weight_scale'])}\n")
        if layer3_size > 0:
            f.write(f"layer3_weight_scale {int(q['layer3_weight_scale'])}\n")
        f.write(f"output_weight_scale {int(q['output_weight_scale'])}\n")
        f.write("w1_i16\n")
        for row in w1_q:
            f.write(" ".join(str(int(x)) for x in row))
            f.write("\n")
        f.write("b1_i32\n")
        f.write(" ".join(str(int(x)) for x in b1_q))
        f.write("\n")
        f.write("w2_i16\n")
        if layer2_size > 0 or heads:
            for row in w2_q:
                f.write(" ".join(str(int(x)) for x in row))
                f.write("\n")
        else:
            f.write(" ".join(str(int(x)) for x in w2_q))
            f.write("\n")
        f.write("b2_i64\n")
        if heads:
            f.write(" ".join(str(int(x)) for x in q["b2_q"]) + "\n")
        elif layer2_size > 0:
            b2_q = np.asarray(q["b2_q"], dtype=np.int64)
            f.write(" ".join(str(int(x)) for x in b2_q))
            f.write("\n")
            w3_q = np.asarray(q["w3_q"], dtype=np.int16)
            f.write("w3_i16\n")
            if layer3_size > 0:
                for row in w3_q:
                    f.write(" ".join(str(int(x)) for x in row))
                    f.write("\n")
            else:
                f.write(" ".join(str(int(x)) for x in w3_q))
                f.write("\n")
            f.write("b3_i64\n")
            if layer3_size > 0:
                b3_q = np.asarray(q["b3_q"], dtype=np.int64)
                f.write(" ".join(str(int(x)) for x in b3_q))
                f.write("\n")
                w4_q = np.asarray(q["w4_q"], dtype=np.int16)
                f.write("w4_i16\n")
                f.write(" ".join(str(int(x)) for x in w4_q))
                f.write("\n")
                f.write("b4_i64\n")
                f.write(f"{int(q['b4_q'])}\n")
            else:
                f.write(f"{int(q['b3_q'])}\n")
        else:
            f.write(f"{int(q['b2_q'])}\n")


def order_perspectives(hidden: np.ndarray, stm: np.ndarray) -> np.ndarray:
    white = hidden[:, WHITE_PERSPECTIVE, :]
    black = hidden[:, BLACK_PERSPECTIVE, :]
    _ = stm
    return np.concatenate([white, black], axis=1)


def predict_numpy(params: dict[str, np.ndarray], indices: np.ndarray, mask: np.ndarray, stm: np.ndarray) -> np.ndarray:
    hidden = params["w1"][indices] * mask[..., None]
    hidden = hidden.sum(axis=2) + params["b1"]
    hidden = np.clip(order_perspectives(hidden, stm), 0.0, 1.0)
    if "w4" in params:
        hidden2 = hidden @ params["w2"] + params["b2"]
        hidden2 = np.clip(hidden2, 0.0, 1.0)
        hidden3 = hidden2 @ params["w3"] + params["b3"]
        hidden3 = np.clip(hidden3, 0.0, 1.0)
        return hidden3 @ params["w4"] + params["b4"]
    if "w3" in params:
        hidden2 = hidden @ params["w2"] + params["b2"]
        hidden2 = np.clip(hidden2, 0.0, 1.0)
        return hidden2 @ params["w3"] + params["b3"]
    if params["w2"].ndim == 2:
        heads = material_head_indices(mask)
        return (hidden @ params["w2"].T + params["b2"])[np.arange(len(mask)), heads]
    return hidden @ params["w2"] + params["b2"]


def predict_quantized_cp(q: dict[str, np.ndarray | int | float],
                         indices: np.ndarray,
                         mask: np.ndarray,
                         stm: np.ndarray) -> np.ndarray:
    w1_q = np.asarray(q["w1_q"], dtype=np.int64)
    b1_q = np.asarray(q["b1_q"], dtype=np.int64)
    w2_q = np.asarray(q["w2_q"], dtype=np.int64)
    hidden_q = w1_q[indices] * mask[..., None]
    hidden_q = hidden_q.sum(axis=2, dtype=np.int64) + b1_q
    hidden_q = np.clip(order_perspectives(hidden_q, stm), 0, int(q["activation_scale"]))
    if int(q.get("layer3_size", 0)) > 0:
        b2_q = np.asarray(q["b2_q"], dtype=np.int64)
        w3_q = np.asarray(q["w3_q"], dtype=np.int64)
        b3_q = np.asarray(q["b3_q"], dtype=np.int64)
        w4_q = np.asarray(q["w4_q"], dtype=np.int64)
        b4_q = np.int64(q["b4_q"])
        hidden2_scale = int(q["activation_scale"]) * int(q["layer2_weight_scale"])
        hidden3_scale = hidden2_scale * int(q["layer3_weight_scale"])
        hidden2_q = hidden_q @ w2_q + b2_q
        hidden2_q = np.clip(hidden2_q, 0, hidden2_scale)
        hidden3_q = hidden2_q @ w3_q + b3_q
        hidden3_q = np.clip(hidden3_q, 0, hidden3_scale)
        output_q = hidden3_q @ w4_q + b4_q
        denom = float(hidden3_scale * int(q["output_weight_scale"]))
        return np.rint(output_q.astype(np.float64) * float(q["output_scale_cp"]) / denom)
    if int(q.get("layer2_size", 0)) > 0:
        b2_q = np.asarray(q["b2_q"], dtype=np.int64)
        w3_q = np.asarray(q["w3_q"], dtype=np.int64)
        b3_q = np.int64(q["b3_q"])
        hidden2_scale = int(q["activation_scale"]) * int(q["layer2_weight_scale"])
        hidden2_q = hidden_q @ w2_q + b2_q
        hidden2_q = np.clip(hidden2_q, 0, hidden2_scale)
        output_q = hidden2_q @ w3_q + b3_q
        denom = float(hidden2_scale * int(q["output_weight_scale"]))
        return np.rint(output_q.astype(np.float64) * float(q["output_scale_cp"]) / denom)
    if w2_q.ndim == 2:
        heads = material_head_indices(mask)
        output_q = (hidden_q @ w2_q.T + q["b2_q"])[np.arange(len(mask)), heads]
        scale = int(q["activation_scale"]) * int(q["output_weight_scale"])
        # Engine clamps at 30000 cp and rounds half-centipawns away from zero.
        magnitude = np.abs(np.clip(output_q, -25 * scale, 25 * scale))
        return np.sign(output_q) * ((magnitude * 1200 + scale // 2) // scale)
    b2_q = np.int64(q["b2_q"])
    output_q = hidden_q @ w2_q + b2_q
    denom = float(int(q["activation_scale"]) * int(q["output_weight_scale"]))
    return np.rint(output_q.astype(np.float64) * float(q["output_scale_cp"]) / denom)


def command_quantize(args: argparse.Namespace) -> int:
    model = load_exported_model(Path(args.input))
    params = {
        "w1": np.asarray(model["w1"], dtype=np.float32),
        "b1": np.asarray(model["b1"], dtype=np.float32),
        "w2": np.asarray(model["w2"], dtype=np.float32),
        "b2": np.asarray(model["b2"], dtype=np.float32),
    }
    if "w3" in model:
        params["w3"] = np.asarray(model["w3"], dtype=np.float32)
        params["b3"] = np.asarray(model["b3"], dtype=np.float32)
    if "w4" in model:
        params["w4"] = np.asarray(model["w4"], dtype=np.float32)
        params["b4"] = np.asarray(model["b4"], dtype=np.float32)
    activation_scale = parse_quant_scale(args.activation_scale, params["w1"], args.scale_cap, "activation_scale")
    if "w4" in params:
        layer2_weight_scale = parse_quant_scale(args.layer2_weight_scale, params["w2"], args.scale_cap, "layer2_weight_scale")
        layer3_weight_scale = parse_quant_scale(args.layer3_weight_scale, params["w3"], args.scale_cap, "layer3_weight_scale")
        output_weight_scale = parse_quant_scale(args.output_weight_scale, params["w4"], args.scale_cap, "output_weight_scale")
    elif "w3" in params:
        layer2_weight_scale = parse_quant_scale(args.layer2_weight_scale, params["w2"], args.scale_cap, "layer2_weight_scale")
        layer3_weight_scale = None
        output_weight_scale = parse_quant_scale(args.output_weight_scale, params["w3"], args.scale_cap, "output_weight_scale")
    else:
        layer2_weight_scale = None
        layer3_weight_scale = None
        output_weight_scale = parse_quant_scale(args.output_weight_scale, params["w2"], args.scale_cap, "output_weight_scale")
    q = quantize_exported_model(model, activation_scale, output_weight_scale, layer2_weight_scale, layer3_weight_scale)
    export_quantized_model(q, Path(args.output))

    fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pppp1pQp/4p3/8/8/4P3/PPPP1PPP/RNB1KBNR w KQkq - 0 1",
        "rnbqkbnr/pppp1pQp/4p3/8/8/4P3/PPPP1PPP/RNB1KBNR b KQkq - 0 1",
        "8/8/8/2k5/8/2K5/4P3/8 w - - 0 1",
    ]
    indices_list = []
    masks_list = []
    stm_list = []
    for fen in fens:
        indices, mask, stm = encode_fen_halfkp(fen)
        indices_list.append(indices)
        masks_list.append(mask)
        stm_list.append(stm)

    rng = np.random.default_rng(args.seed)
    for _ in range(args.random_checks):
        count = int(rng.integers(2, MAX_ACTIVE + 1))
        indices = np.zeros((PERSPECTIVE_COUNT, MAX_ACTIVE), dtype=np.uint16)
        mask = np.zeros((PERSPECTIVE_COUNT, MAX_ACTIVE), dtype=np.bool_)
        for perspective in range(PERSPECTIVE_COUNT):
            active = rng.choice(FEATURE_COUNT, size=count, replace=False)
            indices[perspective, :count] = active.astype(np.uint16)
            mask[perspective, :count] = True
        indices_list.append(indices)
        masks_list.append(mask)
        stm_list.append(int(rng.integers(0, 2)))

    indices_arr = np.stack(indices_list)
    mask_arr = np.stack(masks_list)
    stm_arr = np.asarray(stm_list, dtype=np.int8)
    float_cp = predict_numpy(params, indices_arr, mask_arr, stm_arr) * float(model["output_scale_cp"])
    quant_cp = predict_quantized_cp(q, indices_arr, mask_arr, stm_arr)
    diff = quant_cp.astype(np.float64) - np.rint(float_cp.astype(np.float64))
    print(f"wrote {args.output}")
    print(f"hidden_size={int(q['hidden_size'])}")
    if int(q.get("layer2_size", 0)) > 0:
        print(f"layer2_size={int(q['layer2_size'])}")
        if int(q.get("layer3_size", 0)) > 0:
            print(f"layer3_size={int(q['layer3_size'])}")
            print(
                f"activation_scale={activation_scale} layer2_weight_scale={layer2_weight_scale} "
                f"layer3_weight_scale={layer3_weight_scale} output_weight_scale={output_weight_scale}"
            )
        else:
            print(f"activation_scale={activation_scale} layer2_weight_scale={layer2_weight_scale} output_weight_scale={output_weight_scale}")
    else:
        print(f"activation_scale={activation_scale} output_weight_scale={output_weight_scale}")
    print(f"compare_positions={len(diff)} mae_cp={float(np.mean(np.abs(diff))):.3f} max_abs_cp={float(np.max(np.abs(diff))):.3f}")
    return 0


def command_make_smoke_model(args: argparse.Namespace) -> int:
    rng = np.random.default_rng(args.seed)
    hidden_size = args.hidden_size
    if hidden_size <= 0:
        raise ValueError("--hidden-size must be positive")
    layer2_size = args.layer2_size
    if layer2_size < 0:
        raise ValueError("--layer2-size cannot be negative")
    layer3_size = args.layer3_size
    if layer3_size < 0:
        raise ValueError("--layer3-size cannot be negative")
    if layer3_size > 0 and layer2_size <= 0:
        raise ValueError("--layer3-size requires --layer2-size > 0")
    params = {
        "w1": rng.normal(0.0, 0.002, size=(FEATURE_COUNT, hidden_size)).astype(np.float32),
        "b1": np.zeros((hidden_size,), dtype=np.float32),
    }
    if layer3_size > 0:
        params.update({
            "w2": rng.normal(0.0, 0.01, size=(PERSPECTIVE_COUNT * hidden_size, layer2_size)).astype(np.float32),
            "b2": np.zeros((layer2_size,), dtype=np.float32),
            "w3": rng.normal(0.0, 0.01, size=(layer2_size, layer3_size)).astype(np.float32),
            "b3": np.zeros((layer3_size,), dtype=np.float32),
            "w4": rng.normal(0.0, 0.01, size=(layer3_size,)).astype(np.float32),
            "b4": np.float32(0.0),
        })
    elif layer2_size > 0:
        params.update({
            "w2": rng.normal(0.0, 0.01, size=(PERSPECTIVE_COUNT * hidden_size, layer2_size)).astype(np.float32),
            "b2": np.zeros((layer2_size,), dtype=np.float32),
            "w3": rng.normal(0.0, 0.01, size=(layer2_size,)).astype(np.float32),
            "b3": np.float32(0.0),
        })
    else:
        params.update({
            "w2": rng.normal(0.0, 0.01, size=(PERSPECTIVE_COUNT * hidden_size,)).astype(np.float32),
            "b2": np.float32(0.0),
        })
    export_model(params, Path(args.output), output_scale_cp=args.output_scale_cp)
    print(f"wrote {args.output}")
    return 0


def command_check_export(args: argparse.Namespace) -> int:
    model = load_exported_model(Path(args.model))
    params = {
        "w1": np.asarray(model["w1"], dtype=np.float32),
        "b1": np.asarray(model["b1"], dtype=np.float32),
        "w2": np.asarray(model["w2"], dtype=np.float32),
        "b2": np.asarray(model["b2"], dtype=np.float32),
    }
    if "w3" in model:
        params["w3"] = np.asarray(model["w3"], dtype=np.float32)
        params["b3"] = np.asarray(model["b3"], dtype=np.float32)
    if "w4" in model:
        params["w4"] = np.asarray(model["w4"], dtype=np.float32)
        params["b4"] = np.asarray(model["b4"], dtype=np.float32)
    indices, mask, stm = encode_fen_halfkp(args.fen)
    pred_norm = float(predict_numpy(params, indices[None, :, :], mask[None, :, :], np.asarray([stm], dtype=np.int8))[0])
    scale = float(model["output_scale_cp"])
    print(f"pred_norm={pred_norm:.9g} pred_cp={pred_norm * scale:.3f}")
    return 0


def command_eval_shards(args: argparse.Namespace) -> int:
    model = load_exported_model(Path(args.model))
    params = {
        "w1": np.asarray(model["w1"], dtype=np.float32),
        "b1": np.asarray(model["b1"], dtype=np.float32),
        "w2": np.asarray(model["w2"], dtype=np.float32),
        "b2": np.asarray(model["b2"], dtype=np.float32),
    }
    if "w3" in model:
        params["w3"] = np.asarray(model["w3"], dtype=np.float32)
        params["b3"] = np.asarray(model["b3"], dtype=np.float32)
    if "w4" in model:
        params["w4"] = np.asarray(model["w4"], dtype=np.float32)
        params["b4"] = np.asarray(model["b4"], dtype=np.float32)

    shard_dir = Path(args.shard_dir)
    if args.split == "val":
        shards = sorted(shard_dir.glob("val_*.npz"))
    elif args.split == "train":
        shards = sorted(shard_dir.glob("train_*.npz"))
    else:
        shards = sorted(shard_dir.glob("train_*.npz")) + sorted(shard_dir.glob("val_*.npz"))
    if not shards:
        raise FileNotFoundError(f"no {args.split} shards found in {shard_dir}")

    scale = float(model["output_scale_cp"])
    total_abs_cp = 0.0
    rows = 0
    bucket_abs = np.zeros(len(MATERIAL_BUCKET_NAMES), dtype=np.float64)
    bucket_counts = np.zeros(len(MATERIAL_BUCKET_NAMES), dtype=np.int64)
    started = time.perf_counter()
    for shard in shards:
        indices, mask, stm, target = load_shard(shard)
        for start in range(0, len(target), args.batch_size):
            stop = min(start + args.batch_size, len(target))
            pred = predict_numpy(params, indices[start:stop], mask[start:stop], stm[start:stop])
            abs_cp = np.abs(pred - target[start:stop]) * scale
            total_abs_cp += float(abs_cp.sum())
            rows += stop - start
            if args.by_material:
                buckets = material_bucket_indices_from_halfkp_batch(indices[start:stop], mask[start:stop])
                bucket_abs += np.bincount(buckets, weights=abs_cp, minlength=len(MATERIAL_BUCKET_NAMES))
                bucket_counts += np.bincount(buckets, minlength=len(MATERIAL_BUCKET_NAMES))
    elapsed = time.perf_counter() - started
    print(f"val_rows={rows}" if args.split == "val" else f"rows={rows}")
    print(f"val_mae_cp={total_abs_cp / max(rows, 1):.2f}" if args.split == "val" else f"mae_cp={total_abs_cp / max(rows, 1):.2f}")
    if args.by_material:
        print(f"{args.split}_bucket_mae_cp {format_bucket_mae(bucket_stats_from_sums(bucket_abs, bucket_counts))}")
    print(f"eval_seconds={elapsed:.1f}")
    return 0


def command_test_encoder(_: argparse.Namespace) -> int:
    startpos = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    indices, mask, stm = encode_fen_halfkp(startpos)
    white_active = set(int(x) for x in indices[WHITE_PERSPECTIVE][mask[WHITE_PERSPECTIVE]])
    black_active = set(int(x) for x in indices[BLACK_PERSPECTIVE][mask[BLACK_PERSPECTIVE]])
    expected = {
        "white perspective white pawn a2": halfkp_index(4, 8, 0, 0),
        "white perspective black pawn a7": halfkp_index(4, 48, 0, 1),
        "black perspective black pawn a7": halfkp_index(4, 8, 0, 0),
        "black perspective white pawn a2": halfkp_index(4, 48, 0, 1),
    }
    print(f"startpos stm={stm} white_active={int(mask[WHITE_PERSPECTIVE].sum())} black_active={int(mask[BLACK_PERSPECTIVE].sum())}")
    if stm != 1:
        raise AssertionError("startpos should be white to move")
    if int(mask[WHITE_PERSPECTIVE].sum()) != 30 or int(mask[BLACK_PERSPECTIVE].sum()) != 30:
        raise AssertionError("startpos should have 30 active HalfKP features per perspective")
    for name, value in expected.items():
        print(f"{name}: {value}")
        active = white_active if name.startswith("white perspective") else black_active
        if value not in active:
            raise AssertionError(f"missing expected feature {name}: {value}")
    print("encoder ok")
    return 0


def command_test_labels(_: argparse.Namespace) -> int:
    cases = [
        ("cp_clip +12", 12.0, "cp_clip", 1200.0, DEFAULT_LABEL_PAWN_SCALE, DEFAULT_LABEL_PAWN_SCALE, 1.0, False),
        ("cp_clip +30", 30.0, "cp_clip", 1200.0, DEFAULT_LABEL_PAWN_SCALE, DEFAULT_LABEL_PAWN_SCALE, 1.0, True),
        ("pawn_linear30 +30", 30.0, "pawn_linear", 1200.0, 30.0, 30.0, 1.0, False),
        ("pawn_linear30 -30", -30.0, "pawn_linear", 1200.0, 30.0, 30.0, -1.0, False),
        ("pawn_linear30 +5", 5.0, "pawn_linear", 1200.0, 30.0, 30.0, 1.0 / 6.0, False),
        ("pawn_linear30 +50", 50.0, "pawn_linear", 1200.0, 30.0, 30.0, 1.0, True),
    ]
    for name, raw, mode, clip_cp, pawn_scale, clip_pawns, expected, expected_clipped in cases:
        actual, clipped = normalize_label(raw, mode, clip_cp, pawn_scale, clip_pawns)
        print(f"{name}: target_norm={actual:.9g} clipped={clipped}")
        if not np.isclose(actual, expected, rtol=0.0, atol=1e-7):
            raise AssertionError(f"{name}: expected {expected}, got {actual}")
        if clipped != expected_clipped:
            raise AssertionError(f"{name}: expected clipped={expected_clipped}, got {clipped}")
    if label_output_scale_cp("pawn_linear", 1200.0, 30.0) != 3000.0:
        raise AssertionError("pawn_linear30 should export output_scale_cp=3000")
    print("label normalization ok")
    return 0


def command_test_augmentation(_: argparse.Namespace) -> int:
    startpos = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    flipped_startpos = color_flip_fen_vertical(startpos)
    expected_startpos = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"
    print(f"flipped_startpos={flipped_startpos}")
    if flipped_startpos != expected_startpos:
        raise AssertionError(f"unexpected flipped startpos: {flipped_startpos!r}")

    fen = "8/8/8/8/8/4P3/8/8 w Kq e3 0 1"
    flipped = color_flip_fen_vertical(fen)
    expected = "8/8/4p3/8/8/8/8/8 b Qk e6 0 1"
    print(f"flipped_sample={flipped}")
    if flipped != expected:
        raise AssertionError(f"expected {expected!r}, got {flipped!r}")
    if symmetry_canonical_split_key(fen) != symmetry_canonical_split_key(flipped):
        raise AssertionError("original and color-flipped FENs must share the same split key")

    horizontal_fen = "8/8/8/8/8/4P3/8/8 w - e3 0 1"
    horizontal = horizontal_flip_fen(horizontal_fen)
    expected_horizontal = "8/8/8/8/8/3P4/8/8 w - d3 0 1"
    print(f"horizontal_sample={horizontal}")
    if horizontal != expected_horizontal:
        raise AssertionError(f"expected {expected_horizontal!r}, got {horizontal!r}")

    color_horizontal = color_flip_fen_vertical(horizontal)
    expected_color_horizontal = "8/8/3p4/8/8/8/8/8 b - d6 0 1"
    print(f"color_horizontal_sample={color_horizontal}")
    if color_horizontal != expected_color_horizontal:
        raise AssertionError(f"expected {expected_color_horizontal!r}, got {color_horizontal!r}")

    if can_horizontal_flip_fen("8/8/8/8/8/4P3/8/8 w K - 0 1"):
        raise AssertionError("horizontal augmentation must skip FENs with castling rights")

    split_keys = {
        symmetry_canonical_split_key(horizontal_fen, include_horizontal=True),
        symmetry_canonical_split_key(color_flip_fen_vertical(horizontal_fen), include_horizontal=True),
        symmetry_canonical_split_key(horizontal, include_horizontal=True),
        symmetry_canonical_split_key(color_horizontal, include_horizontal=True),
    }
    if len(split_keys) != 1:
        raise AssertionError("all color/horizontal symmetry variants must share one split key")

    print("augmentation transforms ok")
    return 0


def build_halfkp_model(jax, jnp, seed, hidden_size, layer2_size, layer3_size, feature_transformer,
                       *, material_heads=False):
    """Shared initial weights and White-POV forward pass for both input paths."""
    key = jax.random.PRNGKey(seed)
    key, k1, k2, k3, k4 = jax.random.split(key, 5)
    params = {
        "w1": jax.random.normal(k1, (FEATURE_COUNT, hidden_size), dtype=jnp.float32) * 0.02,
        "b1": jnp.zeros((hidden_size,), dtype=jnp.float32),
    }
    if layer3_size > 0:
        params.update({
            "w2": jax.random.normal(k2, (PERSPECTIVE_COUNT * hidden_size, layer2_size), dtype=jnp.float32) * 0.02,
            "b2": jnp.zeros((layer2_size,), dtype=jnp.float32),
            "w3": jax.random.normal(k3, (layer2_size, layer3_size), dtype=jnp.float32) * 0.02,
            "b3": jnp.zeros((layer3_size,), dtype=jnp.float32),
            "w4": jax.random.normal(k4, (layer3_size,), dtype=jnp.float32) * 0.02,
            "b4": jnp.array(0.0, dtype=jnp.float32),
        })
    elif layer2_size > 0:
        params.update({
            "w2": jax.random.normal(k2, (PERSPECTIVE_COUNT * hidden_size, layer2_size), dtype=jnp.float32) * 0.02,
            "b2": jnp.zeros((layer2_size,), dtype=jnp.float32),
            "w3": jax.random.normal(k3, (layer2_size,), dtype=jnp.float32) * 0.02,
            "b3": jnp.array(0.0, dtype=jnp.float32),
        })
    else:
        params.update({
            "w2": jax.random.normal(k2, (PERSPECTIVE_COUNT * hidden_size,), dtype=jnp.float32) * 0.02,
            "b2": jnp.array(0.0, dtype=jnp.float32),
        })

    if material_heads:
        if layer2_size or layer3_size or not 1 <= hidden_size <= 512:
            raise ValueError("material heads require a single feature transformer")
        # Same PRNG keys as E1. Only the initial values are shared.
        for key in ("w2", "b2"):
            params[key] = jnp.broadcast_to(params[key], (HEAD_COUNT,) + params[key].shape)

    def halfkp_feature_transform_materialized(w1, b1, indices, mask):
        hidden = w1[indices] * mask[..., None]
        return hidden.sum(axis=2) + b1

    def halfkp_perspective_feature_transform_slotwise(w1, b1, indices, mask):
        hidden = jnp.zeros((indices.shape[0], b1.shape[0]), dtype=w1.dtype)
        for slot in range(indices.shape[1]):
            active = mask[:, slot:slot + 1].astype(w1.dtype)
            hidden = hidden + w1[indices[:, slot]] * active
        return hidden + b1

    def forward(p, indices, mask, stm, *, all_heads=False):
        if feature_transformer == "materialized":
            hidden_by_perspective = halfkp_feature_transform_materialized(p["w1"], p["b1"], indices, mask)
            white = hidden_by_perspective[:, WHITE_PERSPECTIVE, :]
            black = hidden_by_perspective[:, BLACK_PERSPECTIVE, :]
        else:
            white = halfkp_perspective_feature_transform_slotwise(
                p["w1"],
                p["b1"],
                indices[:, WHITE_PERSPECTIVE, :],
                mask[:, WHITE_PERSPECTIVE, :],
            )
            black = halfkp_perspective_feature_transform_slotwise(
                p["w1"],
                p["b1"],
                indices[:, BLACK_PERSPECTIVE, :],
                mask[:, BLACK_PERSPECTIVE, :],
            )
        _ = stm
        hidden = jnp.clip(jnp.concatenate([white, black], axis=1), 0.0, 1.0)
        if layer3_size > 0:
            hidden2 = hidden @ p["w2"] + p["b2"]
            hidden2 = jnp.clip(hidden2, 0.0, 1.0)
            hidden3 = hidden2 @ p["w3"] + p["b3"]
            hidden3 = jnp.clip(hidden3, 0.0, 1.0)
            return hidden3 @ p["w4"] + p["b4"]
        if layer2_size > 0:
            hidden2 = hidden @ p["w2"] + p["b2"]
            hidden2 = jnp.clip(hidden2, 0.0, 1.0)
            return hidden2 @ p["w3"] + p["b3"]
        if p["w2"].ndim == 2:
            scores = hidden @ p["w2"].T + p["b2"]
            if all_heads:
                return scores
            heads = (mask[:, 0].sum(axis=1, dtype=jnp.int32) + 1) // 8
            # Malformed masks are rejected by the trainer's per-step counts.
            return scores[jnp.arange(len(mask)), jnp.clip(heads, 0, HEAD_COUNT-1)]
        return hidden @ p["w2"] + p["b2"]

    return params, forward


def command_train(args: argparse.Namespace) -> int:
    try:
        import jax
        import jax.numpy as jnp
        import optax
    except ImportError as exc:
        print("training requires jax and optax; install the matching training requirements", file=sys.stderr)
        raise exc

    shard_dir = Path(args.shard_dir)
    train_shards = sorted(shard_dir.glob("train_*.npz"))
    if not train_shards:
        raise FileNotFoundError(f"no train shards found in {shard_dir}")
    manifest = load_shard_manifest(shard_dir)
    output_scale_cp = float(manifest["output_scale_cp"])
    if output_scale_cp <= 0.0:
        raise ValueError(f"manifest output_scale_cp must be positive: {output_scale_cp}")
    validation_shard_dir = Path(args.validation_shard_dir) if args.validation_shard_dir else shard_dir
    validation_manifest = load_shard_manifest(validation_shard_dir)
    validation_output_scale_cp = float(validation_manifest["output_scale_cp"])
    if abs(validation_output_scale_cp - output_scale_cp) > 1e-6:
        raise ValueError(
            f"validation output_scale_cp mismatch: train={output_scale_cp:g} "
            f"validation={validation_output_scale_cp:g}"
        )
    val_indices, val_mask, val_stm, val_target = load_validation(validation_shard_dir)

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    manifest_train_rows = manifest.get("train_rows")
    expected_train_rows_per_epoch = None
    expected_dropped_train_rows = None
    if isinstance(manifest_train_rows, int) and manifest_train_rows >= 0:
        expected_dropped_train_rows = manifest_train_rows % args.batch_size
        expected_train_rows_per_epoch = manifest_train_rows - expected_dropped_train_rows
    manifest_val_rows = validation_manifest.get("val_rows")
    if isinstance(manifest_val_rows, int) and manifest_val_rows != len(val_target):
        print(
            f"warning: validation manifest val_rows={manifest_val_rows} but loaded validation_rows={len(val_target)}",
            flush=True,
        )
    hidden_size = args.hidden_size
    if hidden_size <= 0:
        raise ValueError("--hidden-size must be positive")
    layer2_size = args.layer2_size
    if layer2_size < 0:
        raise ValueError("--layer2-size cannot be negative")
    layer3_size = args.layer3_size
    if layer3_size < 0:
        raise ValueError("--layer3-size cannot be negative")
    if layer3_size > 0 and layer2_size <= 0:
        raise ValueError("--layer3-size requires --layer2-size > 0")
    full_validation_interval = max(1, int(args.full_validation_interval))
    quick_validation_rows = max(0, int(args.quick_validation_rows))
    lr_step_epochs = parse_lr_step_epochs(args.lr_step_epochs)
    if args.learning_rate <= 0.0:
        raise ValueError("--learning-rate must be positive")
    if args.min_learning_rate < 0.0:
        raise ValueError("--min-learning-rate cannot be negative")
    if args.min_learning_rate > args.learning_rate:
        raise ValueError("--min-learning-rate cannot exceed --learning-rate")
    if not (0.0 < args.lr_step_decay <= 1.0):
        raise ValueError("--lr-step-decay must be > 0 and <= 1")
    if args.lr_schedule == "step" and not lr_step_epochs:
        raise ValueError("--lr-schedule step requires --lr-step-epochs, for example 20,40")
    train_batches_per_epoch = None
    if expected_train_rows_per_epoch is not None:
        train_batches_per_epoch = expected_train_rows_per_epoch // args.batch_size
    if train_batches_per_epoch is None or train_batches_per_epoch <= 0:
        train_batches_per_epoch = max(1, len(train_shards))
    total_schedule_steps = args.max_train_batches if args.max_train_batches else train_batches_per_epoch * args.epochs
    total_schedule_steps = max(1, int(total_schedule_steps))
    print(f"hidden_size={hidden_size}", flush=True)
    if layer2_size > 0:
        print(f"layer2_size={layer2_size}", flush=True)
    if layer3_size > 0:
        print(f"layer3_size={layer3_size}", flush=True)
    print(f"label_mode={manifest.get('label_mode', DEFAULT_LABEL_MODE)} output_scale_cp={output_scale_cp:g}", flush=True)
    print(f"feature_transformer={args.feature_transformer}", flush=True)
    if expected_train_rows_per_epoch is not None and expected_dropped_train_rows is not None:
        print(
            f"manifest_train_rows={manifest_train_rows} expected_train_rows_per_epoch={expected_train_rows_per_epoch} "
            f"expected_dropped_train_rows={expected_dropped_train_rows}",
            flush=True,
        )
    print(f"validation_rows={len(val_target)}", flush=True)
    if validation_shard_dir != shard_dir:
        print(f"validation_shard_dir={validation_shard_dir}", flush=True)
    print(
        f"full_validation_interval={full_validation_interval} quick_validation_rows={quick_validation_rows}",
        flush=True,
    )
    print(
        f"lr_schedule={args.lr_schedule} learning_rate={args.learning_rate:g} "
        f"min_learning_rate={args.min_learning_rate:g} train_batches_per_epoch={train_batches_per_epoch}",
        flush=True,
    )
    val_buckets = np.empty((len(val_target),), dtype=np.uint8)
    for start in range(0, len(val_target), 1_000_000):
        stop = min(start + 1_000_000, len(val_target))
        val_buckets[start:stop] = material_bucket_indices_from_halfkp_batch(
            val_indices[start:stop],
            val_mask[start:stop],
        )
    val_bucket_counts = np.bincount(val_buckets, minlength=len(MATERIAL_BUCKET_NAMES)).astype(np.int64)
    initial_bucket_stats = bucket_stats_from_sums(np.zeros(len(MATERIAL_BUCKET_NAMES), dtype=np.float64), val_bucket_counts)
    print("val_material_bucket_rows=" + " ".join(
        f"{name}={int(initial_bucket_stats[name]['rows'])}" for name in MATERIAL_BUCKET_NAMES
    ), flush=True)
    print_bucket_row_warnings(initial_bucket_stats, "validation")

    feature_transformer = args.feature_transformer
    params, forward = build_halfkp_model(jax, jnp, args.seed, hidden_size, layer2_size,
                                         layer3_size, feature_transformer)
    def lr_schedule_fn(step):
        if args.lr_schedule == "constant":
            return jnp.asarray(args.learning_rate, dtype=jnp.float32)
        step_f = jnp.asarray(step, dtype=jnp.float32)
        if args.lr_schedule == "cosine":
            progress = jnp.minimum(step_f / max(total_schedule_steps - 1, 1), 1.0)
            cosine = 0.5 * (1.0 + jnp.cos(jnp.pi * progress))
            return args.min_learning_rate + (args.learning_rate - args.min_learning_rate) * cosine
        epoch_index = (jnp.asarray(step, dtype=jnp.int32) // train_batches_per_epoch) + 1
        drops = jnp.asarray(0, dtype=jnp.int32)
        for boundary in lr_step_epochs:
            drops = drops + (epoch_index >= boundary).astype(jnp.int32)
        lr = args.learning_rate * jnp.power(args.lr_step_decay, drops.astype(jnp.float32))
        return jnp.maximum(lr, args.min_learning_rate)

    def learning_rate_for_step(step: int) -> float:
        return float(lr_schedule_fn(jnp.asarray(step, dtype=jnp.int32)))

    tx = optax.adamw(lr_schedule_fn, weight_decay=args.weight_decay)
    opt_state = tx.init(params)


    def loss_fn(p, indices, mask, stm, target):
        pred = forward(p, indices, mask, stm)
        return optax.huber_loss(pred, target, delta=args.huber_delta).mean()

    def train_step(p, state, indices, mask, stm, target):
        loss, grads = jax.value_and_grad(loss_fn)(p, indices, mask, stm, target)
        updates, state = tx.update(grads, state, p)
        p = optax.apply_updates(p, updates)
        return p, state, loss
    train_step = jax.jit(train_step, donate_argnums=(0, 1))

    @jax.jit
    def eval_predict(p, indices, mask, stm):
        return forward(p, indices, mask, stm)

    @jax.jit
    def eval_batch(p, indices, mask, stm, target):
        pred = forward(p, indices, mask, stm)
        return jnp.mean(jnp.abs(pred - target)) * output_scale_cp

    def validation_mae_cp(p, row_limit: int = 0) -> float:
        total = 0.0
        rows = 0
        limit = min(len(val_target), row_limit) if row_limit else len(val_target)
        for start in range(0, limit, args.batch_size):
            stop = min(start + args.batch_size, limit)
            mae = eval_batch(
                p,
                jnp.asarray(val_indices[start:stop]),
                jnp.asarray(val_mask[start:stop]),
                jnp.asarray(val_stm[start:stop]),
                jnp.asarray(val_target[start:stop]),
            )
            batch_rows = stop - start
            total += float(mae) * batch_rows
            rows += batch_rows
        return total / max(rows, 1)

    def validation_metrics_cp(p) -> tuple[float, dict[str, dict[str, float | int | None]]]:
        total = 0.0
        rows = 0
        bucket_abs = np.zeros(len(MATERIAL_BUCKET_NAMES), dtype=np.float64)
        bucket_counts = np.zeros(len(MATERIAL_BUCKET_NAMES), dtype=np.int64)
        for start in range(0, len(val_target), args.batch_size):
            stop = min(start + args.batch_size, len(val_target))
            pred = np.asarray(
                eval_predict(
                    p,
                    jnp.asarray(val_indices[start:stop]),
                    jnp.asarray(val_mask[start:stop]),
                    jnp.asarray(val_stm[start:stop]),
                )
            )
            abs_cp = np.abs(pred - val_target[start:stop]) * output_scale_cp
            buckets = val_buckets[start:stop]
            total += float(abs_cp.sum())
            rows += stop - start
            bucket_abs += np.bincount(buckets, weights=abs_cp, minlength=len(MATERIAL_BUCKET_NAMES))
            bucket_counts += np.bincount(buckets, minlength=len(MATERIAL_BUCKET_NAMES))
        return total / max(rows, 1), bucket_stats_from_sums(bucket_abs, bucket_counts)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "training_log.jsonl"
    best_metrics_path = output_dir / "best_metrics.json"
    best_mae = math.inf
    batches_seen = 0
    rng = random.Random(args.seed)
    prefetch_batches = max(0, int(args.prefetch_batches))
    start_epoch = 1
    resume_from = Path(args.resume_from) if args.resume_from else None
    checkpoint_interval = max(0, int(args.checkpoint_interval))
    stop_after_epochs = max(0, int(args.stop_after_epochs))

    def checkpoint_metadata(epoch: int) -> dict[str, object]:
        return {
            "format": "shakeybot-training-checkpoint-v1",
            "feature_set": "HalfKP",
            "epoch": epoch,
            "global_step": batches_seen,
            "best_val_mae_cp": best_mae if math.isfinite(best_mae) else None,
            "hidden_size": hidden_size,
            "layer2_size": layer2_size,
            "layer3_size": layer3_size,
            "batch_size": args.batch_size,
            "feature_transformer": feature_transformer,
            "learning_rate": args.learning_rate,
            "min_learning_rate": args.min_learning_rate,
            "lr_schedule": args.lr_schedule,
            "lr_step_epochs": list(lr_step_epochs),
            "lr_step_decay": args.lr_step_decay,
            "weight_decay": args.weight_decay,
            "huber_delta": args.huber_delta,
            "output_scale_cp": output_scale_cp,
        }

    def save_checkpoint(epoch: int) -> Path:
        path = output_dir / f"checkpoint_epoch_{epoch:03d}.npz"
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        payload: dict[str, np.ndarray] = {
            f"param_{k}": np.asarray(v, dtype=np.float32) for k, v in params.items()
        }
        payload["metadata_json"] = np.asarray(json.dumps(checkpoint_metadata(epoch), sort_keys=True))
        payload["opt_state_pickle"] = checkpoint_bytes(jax.device_get(opt_state))
        payload["rng_state_pickle"] = checkpoint_bytes(rng.getstate())
        with tmp_path.open("wb") as f:
            np.savez(f, **payload)
        tmp_path.replace(path)
        return path

    def load_checkpoint(path: Path) -> tuple[dict[str, object], object, dict[str, object], object | None]:
        with np.load(path) as data:
            metadata = json.loads(str(data["metadata_json"].item()))
            loaded_params = {
                name.removeprefix("param_"): jnp.asarray(data[name])
                for name in data.files
                if name.startswith("param_")
            }
            loaded_opt_state = checkpoint_loads(data["opt_state_pickle"])
            loaded_rng_state = checkpoint_loads(data["rng_state_pickle"]) if "rng_state_pickle" in data.files else None
        expected_keys = set(params)
        if set(loaded_params) != expected_keys:
            raise ValueError(f"{path} params mismatch: expected {sorted(expected_keys)}, got {sorted(loaded_params)}")
        for name, value in loaded_params.items():
            if value.shape != params[name].shape:
                raise ValueError(f"{path} param {name} shape mismatch: expected {params[name].shape}, got {value.shape}")
        expected_meta = {
            "feature_set": "HalfKP",
            "hidden_size": hidden_size,
            "layer2_size": layer2_size,
            "layer3_size": layer3_size,
            "batch_size": args.batch_size,
        }
        for key_name, expected in expected_meta.items():
            if metadata.get(key_name) != expected:
                raise ValueError(f"{path} metadata {key_name} mismatch: expected {expected}, got {metadata.get(key_name)}")
        if abs(float(metadata.get("output_scale_cp", output_scale_cp)) - output_scale_cp) > 1e-6:
            raise ValueError(f"{path} output_scale_cp mismatch")
        loaded_opt_state = jax.tree_util.tree_map(jnp.asarray, loaded_opt_state)
        return loaded_params, loaded_opt_state, metadata, loaded_rng_state

    if resume_from:
        params, opt_state, resume_meta, resume_rng_state = load_checkpoint(resume_from)
        start_epoch = int(resume_meta["epoch"]) + 1
        batches_seen = int(resume_meta.get("global_step", 0))
        loaded_best = resume_meta.get("best_val_mae_cp")
        best_mae = float(loaded_best) if loaded_best is not None else math.inf
        if resume_rng_state is not None:
            rng.setstate(resume_rng_state)
        if not log_path.exists():
            log_path.write_text("", encoding="utf-8")
        print(
            f"resumed_checkpoint={resume_from} start_epoch={start_epoch} "
            f"global_step={batches_seen} best_val_mae_cp={best_mae:.2f}",
            flush=True,
        )
    else:
        log_path.write_text("", encoding="utf-8")

    def copy_halfkp_rows(indices, mask, stm, target, rows):
        return (
            np.ascontiguousarray(indices[rows]),
            np.ascontiguousarray(mask[rows]),
            np.ascontiguousarray(stm[rows]),
            np.ascontiguousarray(target[rows]),
        )

    def append_halfkp_rows(left, right):
        if left is None:
            return right
        return tuple(np.concatenate((a, b), axis=0) for a, b in zip(left, right))

    def iter_epoch_train_batches(shards, dropped_rows_out):
        pending = None
        for shard in shards:
            indices, mask, stm, target = load_shard(shard)
            order = np.arange(len(target))
            rng.shuffle(order)
            start = 0

            if pending is not None:
                needed = args.batch_size - pending[0].shape[0]
                take = min(needed, len(order))
                if take:
                    pending = append_halfkp_rows(pending, copy_halfkp_rows(indices, mask, stm, target, order[:take]))
                    start = take
                if pending[0].shape[0] == args.batch_size:
                    yield tuple(np.ascontiguousarray(array) for array in pending)
                    pending = None
                else:
                    continue

            usable_stop = start + ((len(order) - start) // args.batch_size) * args.batch_size
            for batch_start in range(start, usable_stop, args.batch_size):
                rows = order[batch_start:batch_start + args.batch_size]
                yield copy_halfkp_rows(indices, mask, stm, target, rows)

            if usable_stop < len(order):
                pending = copy_halfkp_rows(indices, mask, stm, target, order[usable_stop:])

        dropped_rows_out[0] = pending[0].shape[0] if pending is not None else 0

    if start_epoch > args.epochs:
        print(f"checkpoint already at epoch {start_epoch - 1}; requested epochs={args.epochs}", flush=True)
        print(f"best_val_mae_cp={best_mae:.2f}", flush=True)
        return 0

    end_epoch = args.epochs
    if stop_after_epochs:
        end_epoch = min(args.epochs, start_epoch + stop_after_epochs - 1)
        print(
            f"stop_after_epochs={stop_after_epochs} stage_epoch_range={start_epoch}-{end_epoch} "
            f"total_schedule_epochs={args.epochs}",
            flush=True,
        )

    for epoch in range(start_epoch, end_epoch + 1):
        epoch_started = time.perf_counter()
        epoch_start_step = batches_seen
        epoch_learning_rate = learning_rate_for_step(epoch_start_step)
        shards = train_shards[:]
        rng.shuffle(shards)
        loss_sum = jnp.array(0.0, dtype=jnp.float32)
        loss_count = 0
        train_rows = 0
        dropped_train_rows = 0
        dropped_rows_out = [0]
        batches = iter_epoch_train_batches(shards, dropped_rows_out)
        for batch_indices, batch_mask, batch_stm, batch_target in prefetch_batches_to_device(
            jax,
            batches,
            prefetch_batches,
        ):
            params, opt_state, loss = train_step(
                params,
                opt_state,
                batch_indices,
                batch_mask,
                batch_stm,
                batch_target,
            )
            loss_sum = loss_sum + loss
            loss_count += 1
            train_rows += args.batch_size
            batches_seen += 1
            if args.max_train_batches and batches_seen >= args.max_train_batches:
                break
        if not (args.max_train_batches and batches_seen >= args.max_train_batches):
            dropped_train_rows = int(dropped_rows_out[0])
            if (
                expected_train_rows_per_epoch is not None
                and expected_dropped_train_rows is not None
                and (train_rows != expected_train_rows_per_epoch or dropped_train_rows != expected_dropped_train_rows)
            ):
                print(
                    f"warning: train row accounting mismatch: train_rows={train_rows} "
                    f"expected_train_rows={expected_train_rows_per_epoch} dropped_train_rows={dropped_train_rows} "
                    f"expected_dropped_train_rows={expected_dropped_train_rows}",
                    flush=True,
                )

        mean_loss = float(loss_sum / loss_count) if loss_count else 0.0
        epoch_seconds = time.perf_counter() - epoch_started
        force_full_validation = bool(args.max_train_batches and batches_seen >= args.max_train_batches)
        full_validation = (
            epoch == 1
            or epoch == end_epoch
            or epoch % full_validation_interval == 0
            or force_full_validation
        )
        bucket_mae: dict[str, dict[str, float | int | None]] | None = None
        mae: float | None = None
        saved_best = False
        if full_validation:
            mae, bucket_mae = validation_metrics_cp(params)
            print(
                f"epoch={epoch} train_loss={mean_loss:.6f} val_mae_cp={mae:.2f} "
                f"lr={epoch_learning_rate:.8g} "
                f"train_rows={train_rows} dropped_train_rows={dropped_train_rows} "
                f"epoch_seconds={epoch_seconds:.1f}",
                flush=True,
            )
            print(f"val_bucket_mae_cp {format_bucket_mae(bucket_mae)}", flush=True)
        elif quick_validation_rows > 0:
            mae = validation_mae_cp(params, row_limit=quick_validation_rows)
            print(
                f"epoch={epoch} train_loss={mean_loss:.6f} quick_val_mae_cp={mae:.2f} "
                f"quick_val_rows={min(len(val_target), quick_validation_rows)} "
                f"lr={epoch_learning_rate:.8g} "
                f"train_rows={train_rows} dropped_train_rows={dropped_train_rows} "
                f"epoch_seconds={epoch_seconds:.1f}",
                flush=True,
            )
        else:
            print(
                f"epoch={epoch} train_loss={mean_loss:.6f} lr={epoch_learning_rate:.8g} train_rows={train_rows} "
                f"dropped_train_rows={dropped_train_rows} epoch_seconds={epoch_seconds:.1f}",
                flush=True,
            )

        if full_validation and mae is not None and mae < best_mae:
            saved_best = True
            best_mae = mae
            best_np = {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}
            np.savez(output_dir / "best_params.npz", **best_np)
            export_model(best_np, output_dir / "halfkp_model.txt", output_scale_cp=output_scale_cp)
            print(f"saved best val_mae_cp={best_mae:.2f}", flush=True)
            best_record = {
                "epoch": epoch,
                "train_loss": mean_loss,
                "val_mae_cp": mae,
                "best_val_mae_cp": best_mae,
                "hidden_size": hidden_size,
                "layer2_size": layer2_size,
                "layer3_size": layer3_size,
                "batch_size": args.batch_size,
                "prefetch_batches": prefetch_batches,
                "feature_transformer": feature_transformer,
                "train_rows": train_rows,
                "dropped_train_rows": dropped_train_rows,
                "learning_rate": epoch_learning_rate,
                "base_learning_rate": args.learning_rate,
                "lr_schedule": args.lr_schedule,
                "output_scale_cp": output_scale_cp,
                "epoch_seconds": epoch_seconds,
                "val_bucket_mae_cp": bucket_mae,
            }
            best_metrics_path.write_text(json.dumps(best_record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        log_record = {
            "epoch": epoch,
            "train_loss": mean_loss,
            "val_mae_cp": mae,
            "best_val_mae_cp": best_mae,
            "saved_best": saved_best,
            "full_validation": full_validation,
            "hidden_size": hidden_size,
            "layer2_size": layer2_size,
            "layer3_size": layer3_size,
            "batch_size": args.batch_size,
            "prefetch_batches": prefetch_batches,
            "feature_transformer": feature_transformer,
            "train_rows": train_rows,
            "dropped_train_rows": dropped_train_rows,
            "learning_rate": epoch_learning_rate,
            "base_learning_rate": args.learning_rate,
            "lr_schedule": args.lr_schedule,
            "global_step": batches_seen,
            "epoch_seconds": epoch_seconds,
            "val_bucket_mae_cp": bucket_mae,
        }
        with log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(log_record, sort_keys=True) + "\n")
        if checkpoint_interval and epoch % checkpoint_interval == 0:
            checkpoint_path = save_checkpoint(epoch)
            print(f"saved checkpoint {checkpoint_path}", flush=True)
        if args.max_train_batches and batches_seen >= args.max_train_batches:
            break

    print(f"best_val_mae_cp={best_mae:.2f}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train/export ShakeyBot HalfKP neural eval.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("preprocess", help="convert CSVs to sparse HalfKP NPZ shards")
    p.add_argument("--input", nargs="+", required=True, help="CSV file(s) or directories")
    p.add_argument("--output-dir", default="training/shards")
    p.add_argument("--shard-rows", type=int, default=DEFAULT_SHARD_ROWS)
    p.add_argument("--validation-permille", type=int, default=50)
    p.add_argument("--clip-cp", type=float, default=OUTPUT_SCALE_CP)
    p.add_argument("--label-mode", choices=("cp_clip", "pawn_linear"), default=DEFAULT_LABEL_MODE)
    p.add_argument("--label-pawn-scale", type=float, default=DEFAULT_LABEL_PAWN_SCALE)
    p.add_argument("--clip-pawns", type=float, default=DEFAULT_LABEL_PAWN_SCALE)
    p.add_argument("--augment-color-flip", action="store_true",
                   help="also emit vertically color-flipped positions with negated labels")
    p.add_argument("--augment-horizontal-flip", action="store_true",
                   help="also emit file-mirrored positions when the FEN has no castling rights")
    p.set_defaults(func=command_preprocess)

    p = sub.add_parser("preprocess-parallel", help="convert CSVs to sparse HalfKP shards using worker processes")
    p.add_argument("--input", nargs="+", required=True, help="CSV file(s) or directories")
    p.add_argument("--output-dir", default="training/shards")
    p.add_argument("--shard-rows", type=int, default=DEFAULT_SHARD_ROWS)
    p.add_argument("--validation-permille", type=int, default=50)
    p.add_argument("--clip-cp", type=float, default=OUTPUT_SCALE_CP)
    p.add_argument("--label-mode", choices=("cp_clip", "pawn_linear"), default=DEFAULT_LABEL_MODE)
    p.add_argument("--label-pawn-scale", type=float, default=DEFAULT_LABEL_PAWN_SCALE)
    p.add_argument("--clip-pawns", type=float, default=DEFAULT_LABEL_PAWN_SCALE)
    p.add_argument("--augment-color-flip", action="store_true",
                   help="also emit vertically color-flipped positions with negated labels")
    p.add_argument("--augment-horizontal-flip", action="store_true",
                   help="also emit file-mirrored positions when the FEN has no castling rights")
    p.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) - 1, 1))
    p.add_argument("--chunk-rows", type=int, default=100_000)
    p.add_argument("--max-rows", type=int, default=0,
                   help="maximum source CSV rows to preprocess; 0 means all rows")
    p.add_argument("--max-in-flight", type=int, default=0,
                   help="maximum chunks queued to workers; 0 means workers * 2")
    p.add_argument("--compression", choices=("compressed", "none"), default="compressed")
    p.set_defaults(func=command_preprocess_parallel)

    p = sub.add_parser("train", help="train the HalfKP model from NPZ shards")
    p.add_argument("--shard-dir", default="training/shards")
    p.add_argument("--validation-shard-dir", default="",
                   help="optional fixed validation shard directory; defaults to --shard-dir")
    p.add_argument("--output-dir", default="training/models")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=8192)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--lr-schedule", choices=("constant", "cosine", "step"), default="constant",
                   help="learning-rate schedule; constant preserves previous behavior")
    p.add_argument("--min-learning-rate", type=float, default=0.0,
                   help="floor learning rate for cosine/step schedules")
    p.add_argument("--lr-step-epochs", default="",
                   help="comma-separated epoch numbers where --lr-schedule step decays at epoch start, e.g. 20,40")
    p.add_argument("--lr-step-decay", type=float, default=0.1,
                   help="multiplicative LR decay for each --lr-step-epochs boundary")
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--huber-delta", type=float, default=0.1)
    p.add_argument("--hidden-size", type=int, default=DEFAULT_HIDDEN_SIZE)
    p.add_argument("--layer2-size", type=int, default=0,
                   help="optional second hidden layer size; 0 keeps the one-layer model format")
    p.add_argument("--layer3-size", type=int, default=0,
                   help="optional third hidden layer size; requires --layer2-size > 0")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--max-train-batches", type=int, default=0)
    p.add_argument("--prefetch-batches", type=int, default=2,
                   help="number of fixed-size training batches to device-prefetch; 0 disables prefetch")
    p.add_argument("--feature-transformer", choices=("materialized", "slotwise"), default="materialized",
                   help="materialized uses the faster gather path; slotwise avoids [batch,perspective,active,hidden] materialization")
    p.add_argument("--full-validation-interval", type=int, default=1,
                   help="run full validation and material-bucket MAE every N epochs; best model saves only on these epochs")
    p.add_argument("--quick-validation-rows", type=int, default=0,
                   help="rows to use for quick non-full validation epochs; 0 skips non-full validation")
    p.add_argument("--resume-from", default="",
                   help="checkpoint_epoch_NNN.npz to resume from")
    p.add_argument("--checkpoint-interval", type=int, default=1,
                   help="save checkpoint_epoch_NNN.npz every N epochs; 0 disables checkpoints")
    p.add_argument("--stop-after-epochs", type=int, default=0,
                   help="run only this many additional epochs after resume; 0 runs through --epochs")
    p.set_defaults(func=command_train)

    p = sub.add_parser("make-smoke-model", help="write a deterministic valid model for engine smoke tests")
    p.add_argument("--output", default="training/models/halfkp_smoke.txt")
    p.add_argument("--hidden-size", type=int, default=DEFAULT_HIDDEN_SIZE)
    p.add_argument("--layer2-size", type=int, default=0)
    p.add_argument("--layer3-size", type=int, default=0)
    p.add_argument("--output-scale-cp", type=float, default=OUTPUT_SCALE_CP)
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(func=command_make_smoke_model)

    p = sub.add_parser("check-export", help="load an exported model and evaluate one FEN in Python")
    p.add_argument("--model", required=True)
    p.add_argument("--fen", default="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    p.set_defaults(func=command_check_export)

    p = sub.add_parser("eval-shards", help="evaluate exported float model on train/val shards")
    p.add_argument("--model", required=True)
    p.add_argument("--shard-dir", required=True)
    p.add_argument("--split", choices=("train", "val", "all"), default="val")
    p.add_argument("--batch-size", type=int, default=8192)
    p.add_argument("--by-material", action="store_true")
    p.set_defaults(func=command_eval_shards)

    p = sub.add_parser("quantize", help="convert a float HalfKP model to quantized text format")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--activation-scale", default="auto",
                   help="int16 scale for w1/b1, or auto")
    p.add_argument("--layer2-weight-scale", default="auto",
                   help="int16 scale for 2L w2/b2, or auto")
    p.add_argument("--layer3-weight-scale", default="auto",
                   help="int16 scale for 3L w3/b3, or auto")
    p.add_argument("--output-weight-scale", default="auto",
                   help="int16 scale for w2/b2, or auto")
    p.add_argument("--scale-cap", type=int, default=32768)
    p.add_argument("--random-checks", type=int, default=4096)
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(func=command_quantize)

    p = sub.add_parser("test-encoder", help="verify HalfKP feature-index convention")
    p.set_defaults(func=command_test_encoder)

    p = sub.add_parser("test-labels", help="verify HalfKP label normalization modes")
    p.set_defaults(func=command_test_labels)

    p = sub.add_parser("test-augmentation", help="verify color-flip augmentation transforms")
    p.set_defaults(func=command_test_augmentation)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    raise SystemExit(main())
