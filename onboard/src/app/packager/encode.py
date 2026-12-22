"""Encode maps as PNG bytes for the uplink (lossless).

    segmentation: 8-bit, one channel, value = class id
    depth:        16-bit, one channel, millimetres (clipped to 0..65535)
    normals:      8-bit RGB, components mapped from [-1, 1] to [0, 255]

The maths is done in torch, on whatever device the map is on. Only the finished
values are copied to the CPU as numpy, because Pillow writes the PNG.
"""

import io

import numpy as np
import torch
from PIL import Image

DEPTH_MAX_MM = 65535


def _to_png(img: Image.Image) -> bytes:
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


def encode_seg(seg: torch.Tensor) -> bytes:
    if seg.dtype != torch.uint8 or seg.ndim != 2:
        raise ValueError(f"seg must be a 2-D uint8 tensor, got {seg.dtype} {tuple(seg.shape)}")
    return _to_png(Image.fromarray(seg.cpu().numpy()))


def encode_depth(depth: torch.Tensor) -> bytes:
    """`depth` in metres. Stored as whole millimetres, so the largest value is 65.535 m."""
    if depth.ndim != 2:
        raise ValueError(f"depth must be 2-D, got shape {tuple(depth.shape)}")
    mm = torch.nan_to_num(depth, nan=0.0, posinf=DEPTH_MAX_MM, neginf=0.0) * 1000.0
    mm = mm.round().clamp(0, DEPTH_MAX_MM).to(torch.int32)
    # uint16 only at the end: torch supports few operations on it
    return _to_png(Image.fromarray(mm.cpu().numpy().astype(np.uint16)))


def encode_normals(normals: torch.Tensor) -> bytes:
    """`normals` is (H, W, 3) with components in [-1, 1]."""
    if normals.ndim != 3 or normals.shape[2] != 3:
        raise ValueError(f"normals must be (H, W, 3), got shape {tuple(normals.shape)}")
    rgb = ((normals + 1.0) * 0.5 * 255.0).round().clamp(0, 255).to(torch.uint8)
    return _to_png(Image.fromarray(rgb.cpu().numpy(), mode="RGB"))
