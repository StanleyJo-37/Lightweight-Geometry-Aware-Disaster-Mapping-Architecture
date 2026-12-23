import torch

from app.inference.calibrate import depth_from_altitude


def test_median_becomes_the_altitude_and_relief_is_kept():
    depth = torch.tensor([[-0.1, 0.0], [0.0, 0.1]])
    out = depth_from_altitude(depth, 50.0)
    assert out.median().item() == 50.0
    assert torch.allclose(out - out.median(), depth - depth.median(), atol=1e-4)


def test_never_negative():
    depth = torch.tensor([[0.0, 0.0], [0.0, -5.0]])
    assert depth_from_altitude(depth, 1.0).min().item() == 0.0
