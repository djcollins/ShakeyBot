"""F1 and frozen E1 evaluated together on the same unpadded validation rows."""
import numpy as np

from training import halfkp_train as hp
from .common import check

SIDES = ("black", "white")
GROUPS = {
    "turn": SIDES,
    "material_turn": tuple(f"{name}/{side}" for name in hp.MATERIAL_BUCKET_NAMES for side in SIDES),
}


def empty(checksum):
    return dict(checkpoint=checksum, e1_seconds=0., groups={})


def update(stats, data, candidate, control):
    """Collect additive statistics only, so validation can pause after any window."""
    target = data["y"].astype(np.float64)
    errors = np.stack((candidate - target, control - target)) * 1200
    check(np.isfinite(errors).all(), "Invalid comparison output")
    turn = data["s"].astype(np.int32)
    material = hp.material_bucket_indices_from_halfkp_batch(data["i"], data["m"])
    indices = dict(turn=turn, material_turn=2*material+turn)
    metrics = dict(rows=None, f1_abs=abs(errors[0]), e1_abs=abs(errors[1]),
                   f1_signed=errors[0], e1_signed=errors[1])
    for name, ids in indices.items():
        totals = stats["groups"].setdefault(name, {})
        for key, values in metrics.items():
            increments = np.bincount(ids, values, minlength=len(GROUPS[name]))
            totals[key] = (increments + totals.get(key, 0)).tolist()


def summary(stats, rows, mae, control_mae):
    result = dict(checkpoint=stats["checkpoint"], e1_seconds=stats["e1_seconds"])
    for group, labels in GROUPS.items():
        totals = stats["groups"][group]
        check(sum(totals["rows"]) == rows, f"Inconsistent {group} validation count")
        for key, expected in (("f1_abs", mae), ("e1_abs", control_mae)):
            check(abs(sum(totals[key])/rows - expected) < 1e-6, f"Inconsistent {group} MAE")
        result[group] = {}
        for idx, label in enumerate(labels):
            n = totals["rows"][idx]
            values = dict(rows=n)
            for model in ("f1", "e1"):
                for metric, key in (("mae_cp", "abs"), ("bias_cp", "signed")):
                    values[f"{model}_{metric}"] = totals[f"{model}_{key}"][idx]/n if n else None
            result[group][label] = values
    return result
