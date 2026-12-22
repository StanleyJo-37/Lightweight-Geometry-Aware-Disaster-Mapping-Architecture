import io
import json
from datetime import UTC, datetime

import torch
from PIL import Image

from app.camera.types import Frame
from app.inference.base import MODEL_SIZE
from app.inference.fake import FakeInference
from app.packager.package import Quality, build_packages
from app.utils.classes import SemanticClass

WEIGHTS = {SemanticClass.BUILDING_MAJOR_DAMAGE: 2.0}


def make():
    image = torch.zeros((640, 640, 3), dtype=torch.uint8)
    frame = Frame(7, datetime(2026, 12, 19, 10, 0, 17, 500000, tzinfo=UTC), image)
    return frame, FakeInference(seed=0).infer(image)


def size(png: bytes) -> tuple[int, int]:
    return Image.open(io.BytesIO(png)).size


def test_each_level_has_the_right_files_and_sizes():
    pk = build_packages(*make(), WEIGHTS)
    assert set(pk[Quality.HIGH].files) == {"seg", "depth", "normals"}
    assert set(pk[Quality.MEDIUM].files) == {"seg", "depth"}
    assert set(pk[Quality.LOW].files) == {"seg"}
    assert size(pk[Quality.HIGH].files["seg"]) == (640, 640)
    assert size(pk[Quality.MEDIUM].files["seg"]) == (320, 320)
    assert size(pk[Quality.MEDIUM].files["depth"]) == (320, 320)
    assert size(pk[Quality.LOW].files["seg"]) == (160, 160)


def test_packages_get_smaller_going_down():
    pk = build_packages(*make(), WEIGHTS)
    assert pk[Quality.HIGH].size > pk[Quality.MEDIUM].size > pk[Quality.LOW].size


def test_damage_summary_is_identical_in_all_levels_and_json_safe():
    pk = build_packages(*make(), WEIGHTS)
    damages = [p.meta["damage"] for p in pk.values()]
    assert damages[0] == damages[1] == damages[2]
    json.dumps(pk[Quality.HIGH].meta)  # no numpy types left


def test_meta_fields():
    frame, result = make()
    meta = build_packages(frame, result, WEIGHTS)[Quality.MEDIUM].meta
    assert meta["frame_seq"] == 7
    assert meta["quality"] == "medium"
    assert meta["captured_at"] == "2026-12-19T10:00:17.500Z"


def test_score_comes_from_full_resolution_shares():
    frame, result = make()
    expected = float((result.seg == 4).float().mean()) * 2.0
    meta = build_packages(frame, result, WEIGHTS)[Quality.LOW].meta
    assert abs(meta["damage"]["score"] - expected) < 1e-5


def test_fake_inference_seg_is_the_coarse_size():
    _, result = make()
    assert result.seg.shape == (80, 80)
    assert result.depth.shape == (MODEL_SIZE, MODEL_SIZE)
