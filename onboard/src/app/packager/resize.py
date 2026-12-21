import numpy as np


def _check_divisible(shape: tuple[int, ...], factor: int) -> None:
    if factor < 1:
        raise ValueError(f"factor must be at least 1, got {factor}")
    h, w = shape[:2]
    if h % factor or w % factor:
        raise ValueError(f"shape {h}x{w} is not divisible by factor {factor}")


def _check_factor(factor: int) -> None:
    if factor < 1:
        raise ValueError(f"factor must be at least 1, got {factor}")


def downscale_seg(seg: np.ndarray, factor: int = 2) -> np.ndarray:
    """Shrink a segmentation map by `factor`, nearest-neighbour.

    Keeps the top-left pixel of every factor x factor block, so the result only
    contains class ids that were in the original (averaging would invent new ones).
    """
    _check_divisible(seg.shape, factor)
    # .copy(): slicing gives a view that keeps the big array alive and is not contiguous
    return seg[::factor, ::factor].copy()


def downscale_depth(depth: np.ndarray, factor: int = 2) -> np.ndarray:
    """Shrink a depth map by `factor`, averaging each factor x factor block."""
    _check_divisible(depth.shape, factor)
    h, w = depth.shape
    blocks = depth.reshape(h // factor, factor, w // factor, factor)
    return blocks.mean(axis=(1, 3), dtype=depth.dtype)


def downscale_normals(normals: np.ndarray, factor: int = 2) -> np.ndarray:
    """Shrink a normals map by `factor`: average each block, then make each vector length 1.

    Averaging unit vectors that point in different directions gives a shorter
    vector, so the result is rescaled back to unit length.
    """
    _check_divisible(normals.shape, factor)
    h, w, c = normals.shape
    blocks = normals.reshape(h // factor, factor, w // factor, factor, c)
    mean = blocks.mean(axis=(1, 3), dtype=normals.dtype)
    length = np.linalg.norm(mean, axis=-1, keepdims=True)
    return mean / np.maximum(length, 1e-12)  # guard: vectors that cancel out exactly


def upscale_seg(seg: np.ndarray, factor: int = 8) -> np.ndarray:
    """Enlarge a segmentation map by `factor`, nearest-neighbour.

    Every pixel becomes a factor x factor block of the same class id, so no new
    ids appear. Inverse of `downscale_seg` for the same factor.
    """
    _check_factor(factor)
    return np.repeat(np.repeat(seg, factor, axis=0), factor, axis=1)
