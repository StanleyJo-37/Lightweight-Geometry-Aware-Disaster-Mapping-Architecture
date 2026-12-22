import torch
import torch.nn.functional as F


def _check_divisible(shape: tuple[int, ...], factor: int) -> None:
    if factor < 1:
        raise ValueError(f"factor must be at least 1, got {factor}")
    h, w = shape[:2]
    if h % factor or w % factor:
        raise ValueError(f"shape {h}x{w} is not divisible by factor {factor}")


def _check_factor(factor: int) -> None:
    if factor < 1:
        raise ValueError(f"factor must be at least 1, got {factor}")


def downscale_seg(seg: torch.Tensor, factor: int = 2) -> torch.Tensor:
    """Shrink a segmentation map by `factor`, nearest-neighbour.

    Keeps the top-left pixel of every factor x factor block, so the result only
    contains class ids that were in the original (averaging would invent new ones).
    """
    _check_divisible(seg.shape, factor)
    # clone: slicing gives a view that keeps the big tensor alive and is not contiguous
    return seg[::factor, ::factor].clone(memory_format=torch.contiguous_format)


def downscale_depth(depth: torch.Tensor, factor: int = 2) -> torch.Tensor:
    """Shrink a depth map by `factor`, averaging each factor x factor block."""
    _check_divisible(depth.shape, factor)
    # avg_pool2d wants (batch, channels, H, W)
    return F.avg_pool2d(depth[None, None], factor)[0, 0]


def downscale_normals(normals: torch.Tensor, factor: int = 2) -> torch.Tensor:
    """Shrink a normals map by `factor`: average each block, then make each vector length 1.

    Averaging unit vectors that point in different directions gives a shorter
    vector, so the result is rescaled back to unit length.
    """
    _check_divisible(normals.shape, factor)
    # (H, W, 3) -> (1, 3, H, W) for the pooling, then back
    mean = F.avg_pool2d(normals.permute(2, 0, 1)[None], factor)[0].permute(1, 2, 0)
    return F.normalize(mean, dim=-1)  # safe for vectors that cancel out exactly


def upscale_seg(seg: torch.Tensor, factor: int = 8) -> torch.Tensor:
    """Enlarge a segmentation map by `factor`, nearest-neighbour.

    Every pixel becomes a factor x factor block of the same class id, so no new
    ids appear. Inverse of `downscale_seg` for the same factor.
    """
    _check_factor(factor)
    return seg.repeat_interleave(factor, dim=0).repeat_interleave(factor, dim=1)
