import numpy as np

from app.utils.classes import NUM_CLASSES, SemanticClass, class_id


def class_shares(seg: np.ndarray) -> np.ndarray:
    """Share of the pixels that belong to each class.

    Returns an array of NUM_CLASSES floats indexed by class id (so [3] is the
    share of class 3). The shares add up to 1. Call this on the full
    resolution map, before any downscaling.
    """
    if seg.max() >= NUM_CLASSES:
        raise ValueError(f"segmentation has class id {seg.max()}, max is {NUM_CLASSES - 1}")
    return np.bincount(seg.ravel(), minlength=NUM_CLASSES) / seg.size


def damage_score(shares: np.ndarray, weights: dict[SemanticClass, float]) -> float:
    """Weighted sum of the shares of the classes listed in `weights`."""
    return float(sum(w * shares[class_id(cls)] for cls, w in weights.items()))


def shares_to_meta(shares: np.ndarray, decimals: int = 4) -> dict[str, float]:
    """The `class_share` field of the uplink meta: {"class id": share}.

    Keys are ids as strings (JSON object keys are strings). Classes whose
    share rounds to zero are left out.
    """
    rounded = {str(i): round(float(s), decimals) for i, s in enumerate(shares)}
    return {k: v for k, v in rounded.items() if v > 0}
