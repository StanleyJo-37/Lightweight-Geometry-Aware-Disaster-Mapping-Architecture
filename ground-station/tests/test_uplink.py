import json

import pytest
from fastapi.testclient import TestClient

from app.factory import create_app
from app.settings import Settings, get_settings


@pytest.fixture
def make_client(tmp_path):
    def make(**overrides):
        app = create_app()
        app.dependency_overrides[get_settings] = lambda: Settings(data_dir=tmp_path, **overrides)
        return TestClient(app)
    return make


def post(client, quality="high", seq=5, mission="m1", **meta_extra):
    meta = {"mission_id": mission, "frame_seq": seq, "quality": quality,
            "kind": "quick", "captured_at": "2026-12-19T10:00:17.500Z", **meta_extra}
    names = {"high": ["seg", "depth", "normals"], "medium": ["seg", "depth"], "low": ["seg"]}[quality]
    files = {n: (f"{n}.png", f"{n}-bytes".encode(), "image/png") for n in names}
    return client.post("/uplink", data={"meta": json.dumps(meta)}, files=files)


def test_stores_package_then_acks(make_client, tmp_path):
    r = post(make_client())
    assert r.status_code == 200
    assert r.json() == {"ok": True, "mission_id": "m1", "frame_seq": 5, "quality": "high"}
    folder = tmp_path / "m1" / "5_high"
    assert sorted(p.name for p in folder.iterdir()) == ["depth.png", "meta.json", "normals.png", "seg.png"]
    assert (folder / "seg.png").read_bytes() == b"seg-bytes"


def test_resend_is_acked_but_not_stored_twice(make_client, tmp_path):
    client = make_client()
    assert post(client).status_code == 200
    assert post(client).json()["ok"] is True
    events = [json.loads(l)["event"] for l in (tmp_path / "m1" / "arrivals.jsonl").read_text().splitlines()]
    assert events == ["stored", "duplicate"]
    assert len(list((tmp_path / "m1").glob("5_*"))) == 1


def test_each_quality_is_its_own_package(make_client, tmp_path):
    client = make_client()
    for q in ("low", "high"):
        assert post(client, quality=q).status_code == 200
    assert (tmp_path / "m1" / "5_low" / "seg.png").exists()
    assert (tmp_path / "m1" / "5_high" / "normals.png").exists()


@pytest.mark.parametrize("bad", [
    {"mission_id": "../evil"},
    {"quality": "full"},
])
def test_bad_meta_rejected(make_client, bad):
    client = make_client()
    meta = {"mission_id": "m1", "frame_seq": 1, "quality": "low", **bad}
    r = client.post("/uplink", data={"meta": json.dumps(meta)},
                    files={"seg": ("seg.png", b"x", "image/png")})
    assert r.status_code == 422


def test_wrong_files_for_quality_rejected(make_client, tmp_path):
    client = make_client()
    meta = {"mission_id": "m1", "frame_seq": 1, "quality": "high"}
    r = client.post("/uplink", data={"meta": json.dumps(meta)},
                    files={"seg": ("seg.png", b"x", "image/png")})
    assert r.status_code == 422
    assert not (tmp_path / "m1").exists()


def test_fail_every_injects_503_and_stores_nothing(make_client, tmp_path):
    import app.apis.uplink as mod
    from itertools import count
    mod._request_counter = count(1)
    client = make_client(fail_every=2)
    assert post(client, seq=1).status_code == 200
    assert post(client, seq=2).status_code == 503
    assert not (tmp_path / "m1" / "2_high").exists()
    assert post(client, seq=2).status_code == 200  # the retry succeeds
