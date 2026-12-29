#!/usr/bin/env python3
"""Authoritative dataset, target, symmetry, and split contract for training.

The raw label is a finite White-POV evaluation measured in pawns. It never
changes sign merely because the FEN side-to-move changes. Color inversion
negates it; horizontal reflection preserves it.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path


DATA_CONTRACT_VERSION = 1
CSV_HEADER = "board,cp"
LABEL_POV = "white"
LABEL_UNIT = "pawns"
SPLIT_HASH_NAME = "fnv1a64_canonical_symmetry_v1"
FNV1A64_OFFSET = 14695981039346656037
FNV1A64_PRIME = 1099511628211
FNV1A64_MASK = (1 << 64) - 1

PIECES = "PNBRQKpnbrqk"
PIECE_COLOR_FLIP = str.maketrans("PNBRQKpnbrqk", "pnbrqkPNBRQK")
CASTLING_COLOR_FLIP = {"K": "k", "Q": "q", "k": "K", "q": "Q"}
CASTLING_ORDER = "KQkq"
FILE_HORIZONTAL_FLIP = str.maketrans("abcdefgh", "hgfedcba")


@dataclass(frozen=True)
class FenInfo:
    fields: tuple[str, str, str, str, str, str]
    board: tuple[str, ...]
    side_to_move: str
    piece_counts: dict[str, int]


def _expand_placement(placement: str) -> tuple[str, ...]:
    ranks = placement.split("/")
    if len(ranks) != 8:
        raise ValueError("FEN placement must contain eight ranks")
    board = ["."] * 64
    for fen_rank, rank_text in enumerate(ranks):
        if not rank_text:
            raise ValueError("FEN ranks may not be empty")
        rank = 7 - fen_rank
        file_ = 0
        previous_digit = False
        for ch in rank_text:
            if ch in "12345678":
                if previous_digit:
                    raise ValueError("FEN rank uses adjacent digit runs")
                file_ += int(ch)
                previous_digit = True
            elif ch in PIECES:
                if file_ >= 8:
                    raise ValueError("FEN rank is wider than eight files")
                board[rank * 8 + file_] = ch
                file_ += 1
                previous_digit = False
            else:
                raise ValueError(f"invalid FEN placement character: {ch!r}")
            if file_ > 8:
                raise ValueError("FEN rank is wider than eight files")
        if file_ != 8:
            raise ValueError("FEN rank is not eight files wide")
    return tuple(board)


def _square(file_: int, rank: int) -> int:
    return rank * 8 + file_


def _attacked(board: tuple[str, ...], target: int, by_white: bool) -> bool:
    file_ = target & 7
    rank = target >> 3

    pawn = "P" if by_white else "p"
    pawn_rank = rank - 1 if by_white else rank + 1
    if 0 <= pawn_rank < 8:
        for pawn_file in (file_ - 1, file_ + 1):
            if 0 <= pawn_file < 8 and board[_square(pawn_file, pawn_rank)] == pawn:
                return True

    knight = "N" if by_white else "n"
    for df, dr in ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)):
        f, r = file_ + df, rank + dr
        if 0 <= f < 8 and 0 <= r < 8 and board[_square(f, r)] == knight:
            return True

    king = "K" if by_white else "k"
    for df in (-1, 0, 1):
        for dr in (-1, 0, 1):
            if df == 0 and dr == 0:
                continue
            f, r = file_ + df, rank + dr
            if 0 <= f < 8 and 0 <= r < 8 and board[_square(f, r)] == king:
                return True

    bishop = "B" if by_white else "b"
    rook = "R" if by_white else "r"
    queen = "Q" if by_white else "q"
    for df, dr, attackers in (
        (1, 1, (bishop, queen)),
        (1, -1, (bishop, queen)),
        (-1, 1, (bishop, queen)),
        (-1, -1, (bishop, queen)),
        (1, 0, (rook, queen)),
        (-1, 0, (rook, queen)),
        (0, 1, (rook, queen)),
        (0, -1, (rook, queen)),
    ):
        f, r = file_ + df, rank + dr
        while 0 <= f < 8 and 0 <= r < 8:
            piece = board[_square(f, r)]
            if piece != ".":
                if piece in attackers:
                    return True
                break
            f += df
            r += dr
    return False


def validate_fen(fen: str) -> FenInfo:
    parts = fen.split()
    if len(parts) != 6:
        raise ValueError("training FEN must contain exactly six fields")
    placement, stm, castling, ep, halfmove, fullmove = parts
    board = _expand_placement(placement)
    if stm not in ("w", "b"):
        raise ValueError("FEN side to move must be 'w' or 'b'")
    if castling != "-":
        if any(ch not in CASTLING_ORDER for ch in castling) or len(set(castling)) != len(castling):
            raise ValueError("invalid or duplicate FEN castling rights")
        if "".join(ch for ch in CASTLING_ORDER if ch in castling) != castling:
            raise ValueError("FEN castling rights must use KQkq order")
    try:
        halfmove_value = int(halfmove)
        fullmove_value = int(fullmove)
    except ValueError as exc:
        raise ValueError("FEN move counters must be integers") from exc
    if halfmove_value < 0 or fullmove_value < 1:
        raise ValueError("invalid FEN move counters")

    counts = {piece: board.count(piece) for piece in PIECES}
    if counts["K"] != 1 or counts["k"] != 1:
        raise ValueError("FEN must contain exactly one king per side")
    for white in (True, False):
        pawn = "P" if white else "p"
        knight = "N" if white else "n"
        bishop = "B" if white else "b"
        rook = "R" if white else "r"
        queen = "Q" if white else "q"
        total = sum(counts[p] for p in (pawn, knight, bishop, rook, queen, "K" if white else "k"))
        if counts[pawn] > 8 or total > 16:
            raise ValueError(f"impossible {'white' if white else 'black'} piece count")
        promotions = (
            max(0, counts[knight] - 2)
            + max(0, counts[bishop] - 2)
            + max(0, counts[rook] - 2)
            + max(0, counts[queen] - 1)
        )
        if promotions > 8 - counts[pawn]:
            raise ValueError(f"impossible {'white' if white else 'black'} promoted material")
    if any(board[sq] in ("P", "p") for sq in list(range(8)) + list(range(56, 64))):
        raise ValueError("pawns may not occupy the first or eighth rank")

    white_king = board.index("K")
    black_king = board.index("k")
    if max(abs((white_king & 7) - (black_king & 7)), abs((white_king >> 3) - (black_king >> 3))) <= 1:
        raise ValueError("kings may not be adjacent")
    white_in_check = _attacked(board, white_king, by_white=False)
    black_in_check = _attacked(board, black_king, by_white=True)
    if white_in_check and black_in_check:
        raise ValueError("both kings may not be in check")
    if (stm == "w" and black_in_check) or (stm == "b" and white_in_check):
        raise ValueError("the side not to move may not be in check")

    required_castling = {"K": ("K", 4, "R", 7), "Q": ("K", 4, "R", 0),
                         "k": ("k", 60, "r", 63), "q": ("k", 60, "r", 56)}
    for right in castling if castling != "-" else "":
        king, king_sq, rook, rook_sq = required_castling[right]
        if board[king_sq] != king or board[rook_sq] != rook:
            raise ValueError("castling rights do not match king and rook placement")

    if ep != "-":
        if len(ep) != 2 or ep[0] not in "abcdefgh" or ep[1] not in "36":
            raise ValueError("invalid FEN en-passant square")
        if (stm == "w" and ep[1] != "6") or (stm == "b" and ep[1] != "3"):
            raise ValueError("en-passant rank disagrees with side to move")
        ep_sq = _square(ord(ep[0]) - ord("a"), int(ep[1]) - 1)
        if board[ep_sq] != ".":
            raise ValueError("en-passant target square must be empty")
        pawn_sq = ep_sq - 8 if stm == "w" else ep_sq + 8
        expected_pawn = "p" if stm == "w" else "P"
        if not 0 <= pawn_sq < 64 or board[pawn_sq] != expected_pawn:
            raise ValueError("en-passant square has no matching double-moved pawn")

    return FenInfo(tuple(parts), board, stm, counts)


def parse_csv_row(line: str) -> tuple[str, float]:
    cleaned = line.rstrip("\r\n")
    if "," not in cleaned:
        raise ValueError("CSV row must contain FEN and label")
    fen, raw_pawns_text = cleaned.rsplit(",", 1)
    if not fen or not raw_pawns_text.strip():
        raise ValueError("CSV row contains an empty FEN or label")
    try:
        raw_pawns = float(raw_pawns_text)
    except ValueError as exc:
        raise ValueError("label must be numeric") from exc
    if not math.isfinite(raw_pawns):
        raise ValueError("label must be finite")
    return fen, raw_pawns


def validate_training_example(fen: str, raw_pawns: float) -> FenInfo:
    if not math.isfinite(raw_pawns):
        raise ValueError("label must be finite")
    return validate_fen(fen)


def flip_piece_placement_color_vertical(placement: str) -> str:
    _expand_placement(placement)
    ranks = placement.split("/")
    return "/".join(rank.translate(PIECE_COLOR_FLIP) for rank in reversed(ranks))


def _compress_rank(cells: list[str]) -> str:
    out: list[str] = []
    empty = 0
    for cell in cells:
        if cell == ".":
            empty += 1
        else:
            if empty:
                out.append(str(empty))
                empty = 0
            out.append(cell)
    if empty:
        out.append(str(empty))
    return "".join(out)


def flip_piece_placement_horizontal(placement: str) -> str:
    board = _expand_placement(placement)
    ranks: list[str] = []
    for rank in range(7, -1, -1):
        cells = [board[_square(file_, rank)] for file_ in range(7, -1, -1)]
        ranks.append(_compress_rank(cells))
    return "/".join(ranks)


def flip_castling_rights_color(castling: str) -> str:
    if castling == "-":
        return "-"
    flipped = {CASTLING_COLOR_FLIP[ch] for ch in castling if ch in CASTLING_COLOR_FLIP}
    return "".join(ch for ch in CASTLING_ORDER if ch in flipped) or "-"


def flip_en_passant_square_vertical(square: str) -> str:
    if square == "-":
        return "-"
    if len(square) != 2 or square[0] not in "abcdefgh" or square[1] not in "12345678":
        raise ValueError("invalid en-passant square")
    return f"{square[0]}{9 - int(square[1])}"


def flip_en_passant_square_horizontal(square: str) -> str:
    if square == "-":
        return "-"
    if len(square) != 2 or square[0] not in "abcdefgh" or square[1] not in "12345678":
        raise ValueError("invalid en-passant square")
    return f"{square[0].translate(FILE_HORIZONTAL_FLIP)}{square[1]}"


def has_castling_rights(fen: str) -> bool:
    parts = fen.split()
    return len(parts) > 2 and parts[2] != "-"


def can_horizontal_flip_fen(fen: str) -> bool:
    return not has_castling_rights(fen)


def color_flip_fen_vertical(fen: str) -> str:
    parts = fen.split()
    if len(parts) < 2:
        raise ValueError("invalid FEN")
    parts[0] = flip_piece_placement_color_vertical(parts[0])
    if parts[1] == "w":
        parts[1] = "b"
    elif parts[1] == "b":
        parts[1] = "w"
    else:
        raise ValueError("invalid side to move")
    if len(parts) > 2:
        parts[2] = flip_castling_rights_color(parts[2])
    if len(parts) > 3:
        parts[3] = flip_en_passant_square_vertical(parts[3])
    return " ".join(parts)


def horizontal_flip_fen(fen: str) -> str:
    if not can_horizontal_flip_fen(fen):
        raise ValueError("horizontal flip requires no castling rights")
    parts = fen.split()
    if len(parts) < 2:
        raise ValueError("invalid FEN")
    parts[0] = flip_piece_placement_horizontal(parts[0])
    if len(parts) > 3:
        parts[3] = flip_en_passant_square_horizontal(parts[3])
    return " ".join(parts)


def position_identity(fen: str) -> str:
    """Return the state fields that affect a position, excluding move clocks."""
    parts = fen.split()
    if len(parts) != 6:
        raise ValueError("training FEN must contain exactly six fields")
    return " ".join(parts[:4])


def symmetry_variants(fen: str, include_horizontal: bool = False) -> tuple[tuple[str, int], ...]:
    """Return (FEN, label sign) pairs for every permitted symmetry."""
    variants: list[tuple[str, int]] = [(fen, 1), (color_flip_fen_vertical(fen), -1)]
    if include_horizontal and can_horizontal_flip_fen(fen):
        horizontal = horizontal_flip_fen(fen)
        variants.extend(((horizontal, 1), (color_flip_fen_vertical(horizontal), -1)))
    return tuple(variants)


def canonical_example_identity(fen: str, include_horizontal: bool = False) -> tuple[str, int]:
    """Return canonical position state and multiplier for a White-POV label."""
    candidates = [(position_identity(candidate), sign) for candidate, sign in symmetry_variants(fen, include_horizontal)]
    return min(candidates, key=lambda candidate: candidate[0])


def symmetry_canonical_split_key(fen: str, include_horizontal: bool = False) -> str:
    placement = fen.split()[0]
    placements = {placement, flip_piece_placement_color_vertical(placement)}
    if include_horizontal and can_horizontal_flip_fen(fen):
        horizontal = flip_piece_placement_horizontal(placement)
        placements.add(horizontal)
        placements.add(flip_piece_placement_color_vertical(horizontal))
    return min(placements)


def fnv1a64(text: str) -> int:
    value = FNV1A64_OFFSET
    for byte in text.encode("utf-8"):
        value ^= byte
        value = (value * FNV1A64_PRIME) & FNV1A64_MASK
    return value


def validation_bucket(fen: str, include_horizontal: bool = False) -> int:
    return fnv1a64(symmetry_canonical_split_key(fen, include_horizontal)) % 1000


def is_validation_position(fen: str, validation_permille: int, include_horizontal: bool = False) -> bool:
    if not 0 <= validation_permille <= 1000:
        raise ValueError("validation_permille must be in 0..1000")
    return validation_bucket(fen, include_horizontal) < validation_permille


def label_output_scale_cp(label_mode: str, clip_cp: float, label_pawn_scale: float) -> float:
    if label_mode == "cp_clip":
        return clip_cp
    if label_mode == "pawn_linear":
        return label_pawn_scale * 100.0
    raise ValueError(f"unsupported label mode: {label_mode}")


def normalize_label(raw_pawns: float, label_mode: str, clip_cp: float,
                    label_pawn_scale: float, clip_pawns: float) -> tuple[float, bool]:
    if not math.isfinite(raw_pawns):
        raise ValueError("label must be finite")
    if label_mode == "cp_clip":
        target_cp = raw_pawns * 100.0
        clipped_cp = min(clip_cp, max(-clip_cp, target_cp))
        return clipped_cp / clip_cp, clipped_cp != target_cp
    if label_mode == "pawn_linear":
        clipped_pawns = min(clip_pawns, max(-clip_pawns, raw_pawns))
        return clipped_pawns / label_pawn_scale, clipped_pawns != raw_pawns
    raise ValueError(f"unsupported label mode: {label_mode}")


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()
