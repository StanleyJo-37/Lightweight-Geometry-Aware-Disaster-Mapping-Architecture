import numpy as np
import pytest

from app.packager.resize import (
    downscale_depth,
    downscale_normals,
    downscale_seg,
    upscale_seg,
)


def make_seg():
    return np.arange(16, dtype=np.uint8).reshape(4, 4)


def test_keeps_the_top_left_pixel_of_each_block():
    out = downscale_seg(make_seg(), 2)
    assert out.tolist() == [[0, 2], [8, 10]]


def test_shape_and_dtype():
    out = downscale_seg(np.zeros((640, 640), dtype=np.uint8), 2)
    assert out.shape == (320, 320)
    assert out.dtype == np.uint8


def test_no_new_class_ids():
    rng = np.random.default_rng(0)
    seg = rng.integers(0, 11, (64, 64), dtype=np.uint8)
    assert np.isin(downscale_seg(seg, 2), seg).all()


def test_result_is_an_independent_copy():
    seg = make_seg()
    out = downscale_seg(seg, 2)
    out[0, 0] = 99
    assert seg[0, 0] == 0
    assert out.flags["C_CONTIGUOUS"]


def test_factor_one_is_unchanged():
    assert np.array_equal(downscale_seg(make_seg(), 1), make_seg())


def test_two_halvings_equal_one_quartering():
    seg = np.random.default_rng(1).integers(0, 11, (16, 16), dtype=np.uint8)
    assert np.array_equal(downscale_seg(downscale_seg(seg, 2), 2), downscale_seg(seg, 4))


@pytest.mark.parametrize("shape, factor", [((5, 5), 2), ((4, 6), 4), ((4, 4), 0)])
def test_bad_size_or_factor_raises(shape, factor):
    with pytest.raises(ValueError):
        downscale_seg(np.zeros(shape, dtype=np.uint8), factor)


# --- depth -------------------------------------------------------------

def test_depth_is_the_mean_of_each_block():
    depth = np.array([[1, 2], [3, 4]], dtype=np.float32)
    assert downscale_depth(depth, 2).tolist() == [[2.5]]


def test_constant_depth_stays_constant_and_keeps_float32():
    out = downscale_depth(np.full((640, 640), 60.0, dtype=np.float32), 2)
    assert out.shape == (320, 320)
    assert out.dtype == np.float32
    assert np.allclose(out, 60.0)


def test_depth_halving_twice_equals_averaging_4x4_blocks():
    depth = np.random.default_rng(2).uniform(50, 70, (16, 16)).astype(np.float32)
    twice = downscale_depth(downscale_depth(depth, 2), 2)
    assert np.allclose(twice, downscale_depth(depth, 4), atol=1e-5)


def test_depth_bad_size_raises():
    with pytest.raises(ValueError):
        downscale_depth(np.zeros((5, 5), dtype=np.float32), 2)


# --- normals -----------------------------------------------------------

def unit_normals(h, w, seed=3):
    rng = np.random.default_rng(seed)
    n = rng.normal(0, 1, (h, w, 3)).astype(np.float32)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def test_normals_come_out_unit_length_float32():
    out = downscale_normals(unit_normals(64, 64), 2)
    assert out.shape == (32, 32, 3)
    assert out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out, axis=-1), 1.0, atol=1e-5)


def test_identical_normals_stay_identical():
    up = np.zeros((4, 4, 3), dtype=np.float32)
    up[..., 2] = 1.0
    out = downscale_normals(up, 2)
    assert np.allclose(out, [0, 0, 1])


def test_opposite_normals_average_gracefully():
    n = np.zeros((2, 2, 3), dtype=np.float32)
    n[0, :, 2] = 1.0   # two vectors up
    n[1, :, 2] = -1.0  # two vectors down: the mean is exactly zero
    out = downscale_normals(n, 2)
    assert np.isfinite(out).all()


def test_normals_bad_size_raises():
    with pytest.raises(ValueError):
        downscale_normals(np.zeros((5, 5, 3), dtype=np.float32), 2)


def test_upscale_seg_repeats_each_pixel_into_a_block():
    out = upscale_seg(np.array([[1, 2], [3, 4]], dtype=np.uint8), 2)
    assert out.tolist() == [[1, 1, 2, 2], [1, 1, 2, 2], [3, 3, 4, 4], [3, 3, 4, 4]]


def test_upscale_seg_shape_and_dtype():
    out = upscale_seg(np.zeros((80, 80), dtype=np.uint8), 8)
    assert out.shape == (640, 640)
    assert out.dtype == np.uint8


def test_upscale_seg_no_new_class_ids():
    seg = np.random.default_rng(2).integers(0, 11, (80, 80), dtype=np.uint8)
    assert np.isin(upscale_seg(seg, 8), seg).all()


def test_upscale_then_downscale_round_trips():
    seg = np.random.default_rng(3).integers(0, 11, (80, 80), dtype=np.uint8)
    assert np.array_equal(downscale_seg(upscale_seg(seg, 8), 8), seg)


def test_upscale_seg_factor_one_is_unchanged():
    assert np.array_equal(upscale_seg(make_seg(), 1), make_seg())


def test_upscale_seg_bad_factor_raises():
    with pytest.raises(ValueError):
        upscale_seg(make_seg(), 0)
