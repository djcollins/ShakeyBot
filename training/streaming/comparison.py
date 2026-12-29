"""C1 and frozen E1 evaluated together on the same unpadded validation rows."""
import numpy as np

from training import halfkp_train as hp
from .common import check

HEADS = ("2-8", "9-16", "17-24", "25-32")
BANDS = ("<-300", "-300..-101", "-100..100", "101..300", ">300")
GROUPS = {
    "heads": HEADS,
    "pieces": tuple(map(str, range(2, 33))),
    "turn": ("black", "white"),
    "target_cp": BANDS,
    "head_turn": tuple(f"{h}/{side}" for h in HEADS for side in ("black", "white")),
    "head_target_cp": tuple(f"{h}/{band}" for h in HEADS for band in BANDS),
}


def empty(checksum):
    return dict(checkpoint=checksum, e1_seconds=0., groups={}, boundaries={})


def update(stats, data, scores, control):
    """Collect additive statistics only, so validation can pause after any window."""
    count = hp.piece_counts(data["m"])
    heads = (count - 1) // 8
    candidate = scores[np.arange(len(count)), heads]
    target = data["y"].astype(np.float64)
    errors = np.stack((candidate - target, control - target)) * 1200
    check(np.isfinite(scores).all() and np.isfinite(errors).all(), "Invalid comparison output")
    turn = data["s"].astype(np.int32)
    # Round the float32 labels back to integral centipawns before binning.
    band = np.searchsorted([-300, -100, 101, 301], np.rint(target * 1200), side="right")
    indices = dict(heads=heads, pieces=count-2, turn=turn, target_cp=band,
                   head_turn=2*heads+turn, head_target_cp=len(BANDS)*heads+band)
    metrics = dict(rows=None, c1_abs=abs(errors[0]), e1_abs=abs(errors[1]),
                   c1_signed=errors[0], e1_signed=errors[1])
    for name, ids in indices.items():
        totals = stats["groups"].setdefault(name, {})
        for key, values in metrics.items():
            increments = np.bincount(ids, values, minlength=len(GROUPS[name]))
            totals[key] = (increments + totals.get(key, 0)).tolist()
    # Two heads see the identical board. A capture would change material too.
    for h, lower in enumerate((8, 16, 24)):
        adjacent = scores[(count == lower) | (count == lower + 1)]
        gap = (adjacent[:, h+1].astype(np.float64) - adjacent[:, h]) * 1200
        item = stats["boundaries"].setdefault(f"{lower}/{lower+1}", dict(rows=0, absolute=0., peak=0.))
        item["rows"] += len(gap)
        item["absolute"] += float(abs(gap).sum())
        item["peak"] = max(item["peak"], float(abs(gap).max(initial=0)))
    return candidate


def summary(stats, rows, mae, control_mae):
    result = dict(checkpoint=stats["checkpoint"], e1_seconds=stats["e1_seconds"], boundaries={})
    for group, labels in GROUPS.items():
        totals = stats["groups"][group]
        check(sum(totals["rows"]) == rows, f"Inconsistent {group} validation count")
        for key, expected in (("c1_abs", mae), ("e1_abs", control_mae)):
            check(abs(sum(totals[key])/rows - expected) < 1e-6, f"Inconsistent {group} MAE")
        result[group] = {}
        for idx, label in enumerate(labels):
            n = totals["rows"][idx]
            values = dict(rows=n)
            for model in ("c1", "e1"):
                for metric, key in (("mae_cp", "abs"), ("bias_cp", "signed")):
                    values[f"{model}_{metric}"] = totals[f"{model}_{key}"][idx]/n if n else None
            result[group][label] = values
    for key, values in stats["boundaries"].items():
        n = values["rows"]
        result["boundaries"][key] = dict(rows=n, mean_abs_cp=values["absolute"]/n if n else None,
                                         max_abs_cp=values["peak"] if n else None)
    return result
