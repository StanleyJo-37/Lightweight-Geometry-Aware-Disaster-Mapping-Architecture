import io

import numpy as np
import pytest
import torch
from PIL import Image

from app.packager.encode import encode_depth, encode_normals, encode_seg


def decode(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data))


def test_seg_round_trip_is_exact():
    seg = np.random.default_rng(0).integers(0, 11, (64, 64), dtype=np.uint8)
    img = decode(encode_seg(torch.from_numpy(seg)))
    assert img.format == "PNG" and img.mode == "L"
    assert np.array_equal(np.asarray(img), seg)


def test_seg_rejects_wrong_dtype():
    with pytest.raises(ValueError):
        encode_seg(torch.zeros((4, 4), dtype=torch.int64))


def test_depth_is_16_bit_millimetres():
    depth = np.array([[0.0, 1.234], [60.0, 65.535]], dtype=np.float32)
    img = decode(encode_depth(torch.from_numpy(depth)))
    assert img.mode == "I;16"
    assert np.asarray(img).tolist() == [[0, 1234], [60000, 65535]]


def test_depth_is_clipped_and_nan_safe():
    depth = np.array([[-5.0, 100.0], [np.nan, np.inf]], dtype=np.float32)
    out = np.asarray(decode(encode_depth(torch.from_numpy(depth))))
    assert out.tolist() == [[0, 65535], [0, 65535]]


def test_depth_error_is_under_half_a_millimetre():
    depth = np.random.default_rng(1).uniform(40, 65, (32, 32)).astype(np.float32)
    back = np.asarray(decode(encode_depth(torch.from_numpy(depth)))).astype(np.float64) / 1000.0
    assert np.abs(back - depth).max() <= 0.0005 + 1e-4  # float32 noise at ~60 m


def test_normals_are_8_bit_rgb_with_the_right_mapping():
    n = np.zeros((2, 2, 3), dtype=np.float32)
    n[..., 2] = 1.0  # straight up
    img = decode(encode_normals(torch.from_numpy(n)))
    assert img.mode == "RGB"
    assert np.asarray(img)[0, 0].tolist() == [128, 128, 255]  # (0,0,1) -> (127.5,127.5,255)


def test_normals_round_trip_within_one_level():
    rng = np.random.default_rng(2)
    n = rng.normal(0, 1, (32, 32, 3)).astype(np.float32)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    back = np.asarray(decode(encode_normals(torch.from_numpy(n)))).astype(np.float64) / 255.0 * 2.0 - 1.0
    assert np.abs(back - n).max() <= 1.0 / 255.0 + 1e-6


def test_normals_wrong_shape_rejected():
    with pytest.raises(ValueError):
        encode_normals(torch.zeros((4, 4)))
