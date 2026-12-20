"""Encode maps as PNG bytes for the uplink (lossless).

    segmentation: 8-bit, one channel, value = class id
    depth:        16-bit, one channel, millimetres (clipped to 0..65535)
    normals:      8-bit RGB, components mapped from [-1, 1] to [0, 255]
"""

import io

import numpy as np
from PIL import Image

DEPTH_MAX_MM = 65535


def _to_png(img: Image.Image) -> bytes:
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


def encode_seg(seg: np.ndarray) -> bytes:
    if seg.dtype != np.uint8 or seg.ndim != 2:
        raise ValueError(f"seg must be a 2-D uint8 array, got {seg.dtype} {seg.shape}")
    return _to_png(Image.fromarray(seg))


def encode_depth(depth: np.ndarray) -> bytes:
    """`depth` in metres. Stored as whole millimetres, so the largest value is 65.535 m."""
    if depth.ndim != 2:
        raise ValueError(f"depth must be 2-D, got shape {depth.shape}")
    mm = np.nan_to_num(depth, nan=0.0, posinf=DEPTH_MAX_MM, neginf=0.0) * 1000.0
    mm = np.clip(np.rint(mm), 0, DEPTH_MAX_MM).astype(np.uint16)
    return _to_png(Image.fromarray(mm))


def encode_normals(normals: np.ndarray) -> bytes:
    """`normals` is (H, W, 3) with components in [-1, 1]."""
    if normals.ndim != 3 or normals.shape[2] != 3:
        raise ValueError(f"normals must be (H, W, 3), got shape {normals.shape}")
    rgb = np.clip(np.rint((normals + 1.0) * 0.5 * 255.0), 0, 255).astype(np.uint8)
    return _to_png(Image.fromarray(rgb, mode="RGB"))
