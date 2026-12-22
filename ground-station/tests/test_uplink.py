import hashlib
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.factory import create_app
from app.settings import FaultConfig, Settings, StorageConfig, get_settings


@pytest.fixture
def make_client(tmp_path):
    def make(**overrides):
        app = create_app()
        settings = Settings(storage=StorageConfig(data_dir=tmp_path), faults=FaultConfig(**overrides))
        app.dependency_overrides[get_settings] = lambda: settings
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
    # Low then high: only the high version is stored, with all three PNGs.
    assert not (tmp_path / "m1" / "5_low").exists()
    assert (tmp_path / "m1" / "5_high" / "normals.png").exists()
    events = [json.loads(l)["event"] for l in (tmp_path / "m1" / "arrivals.jsonl").read_text().splitlines()]
    assert events == ["stored", "upgraded"]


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


def test_high_then_low_keeps_high_and_acks_low(make_client, tmp_path):
    client = make_client()
    r1 = post(client, quality="high")
    assert r1.status_code == 200
    assert r1.json()["quality"] == "high"
    r2 = post(client, quality="low")
    assert r2.status_code == 200
    assert r2.json()["quality"] == "low"  # the quality just received
    # High version unchanged: still all three PNGs.
    assert (tmp_path / "m1" / "5_high" / "normals.png").exists()
    assert not (tmp_path / "m1" / "5_low").exists()
    events = [json.loads(l)["event"] for l in (tmp_path / "m1" / "arrivals.jsonl").read_text().splitlines()]
    assert events == ["stored", "ignored"]


def test_wrong_files_for_quality_rejected(make_client, tmp_path):
    client = make_client()
    meta = {"mission_id": "m1", "frame_seq": 1, "quality": "high"}
    r = client.post("/uplink", data={"meta": json.dumps(meta)},
                    files={"seg": ("seg.png", b"x", "image/png")})
    assert r.status_code == 422
    assert not (tmp_path / "m1").exists()


def test_fail_every_injects_503_and_stores_nothing(make_client, tmp_path):
    client = make_client(fail_every=2)
    assert post(client, seq=1).status_code == 200
    assert post(client, seq=2).status_code == 503
    assert not (tmp_path / "m1" / "2_high").exists()
    assert post(client, seq=2).status_code == 200  # the retry succeeds


# --- resumable chunked upload ---------------------------------------------

NAMES = {"high": ["seg", "depth", "normals"], "medium": ["seg", "depth"], "low": ["seg"]}


def make_blob(quality="high", seq=5, mission="m1", png_size=40, **meta_extra) -> bytes:
    """The multipart body the drone builds once per package (meta + PNG parts)."""
    meta = {"mission_id": mission, "frame_seq": seq, "quality": quality,
            "kind": "quick", "captured_at": "2026-12-19T10:00:17.500Z", **meta_extra}
    files = {n: (f"{n}.png", (n.encode() + b"-") * png_size, "image/png") for n in NAMES[quality]}
    return httpx.Request("POST", "http://x", data={"meta": json.dumps(meta)}, files=files).read()


def start(client, blob, quality="high", seq=5, mission="m1", sha=None, **extra):
    body = {"mission_id": mission, "frame_seq": seq, "quality": quality, "kind": "quick",
            "total_bytes": len(blob), "sha256": sha or hashlib.sha256(blob).hexdigest(), **extra}
    return client.post("/uplink/start", json=body)


def put(client, upload_id, blob, offset, size):
    return client.put(f"/uplink/{upload_id}", params={"offset": offset}, content=blob[offset:offset + size])


def upload(client, blob, chunk=64, **kw):
    """Start, then PUT every chunk. Returns the response to the last chunk."""
    r = start(client, blob, **kw)
    assert r.status_code == 200
    uid, offset = r.json()["upload_id"], r.json().get("received", 0)
    if r.json()["complete"]:
        return r
    while True:
        r = put(client, uid, blob, offset, chunk)
        assert r.status_code == 200, r.text
        if r.json()["complete"]:
            return r
        offset = r.json()["received"]


def arrival_events(tmp_path, mission="m1"):
    lines = (tmp_path / mission / "arrivals.jsonl").read_text().splitlines()
    return [json.loads(l)["event"] for l in lines]


def test_chunked_upload_stores_package_then_acks(make_client, tmp_path):
    client = make_client()
    blob = make_blob()
    r = upload(client, blob)
    assert r.json() == {"received": len(blob), "complete": True, "ok": True,
                        "mission_id": "m1", "frame_seq": 5, "quality": "high"}
    folder = tmp_path / "m1" / "5_high"
    assert sorted(p.name for p in folder.iterdir()) == ["depth.png", "meta.json", "normals.png", "seg.png"]
    assert (folder / "seg.png").read_bytes() == b"seg-" * 40
    assert not (tmp_path / ".uploads" / "m1.5.high" / "blob.part").exists()
    assert arrival_events(tmp_path) == ["stored"]


def test_start_returns_stable_upload_id_and_resumes(make_client):
    client = make_client()
    blob = make_blob()
    first = start(client, blob).json()
    assert first == {"upload_id": "m1.5.high", "received": 0, "complete": False}
    assert put(client, first["upload_id"], blob, 0, 100).json() == {"received": 100, "complete": False}
    # The drone restarts: same package -> same id, and the server says where to continue.
    again = start(client, blob).json()
    assert again == {"upload_id": "m1.5.high", "received": 100, "complete": False}
    assert client.get("/uplink/m1.5.high").json() == {"received": 100, "complete": False}


def test_wrong_offset_returns_current_received_and_appends_nothing(make_client):
    client = make_client()
    blob = make_blob()
    uid = start(client, blob).json()["upload_id"]
    put(client, uid, blob, 0, 50)
    assert put(client, uid, blob, 80, 50).json() == {"received": 50, "complete": False}  # gap
    assert put(client, uid, blob, 0, 50).json() == {"received": 50, "complete": False}   # repeat
    assert client.get(f"/uplink/{uid}").json()["received"] == 50


def test_resend_of_stored_package_is_acked_not_stored_twice(make_client, tmp_path):
    client = make_client()
    blob = make_blob()
    upload(client, blob)
    r = start(client, blob)
    assert r.json()["ok"] is True and r.json()["complete"] is True
    assert arrival_events(tmp_path) == ["stored", "duplicate"]
    assert len(list((tmp_path / "m1").glob("5_*"))) == 1
    # A late chunk for a finished upload is acked again too.
    assert put(client, "m1.5.high", blob, 0, 10).json()["ok"] is True
    assert client.get("/uplink/m1.5.high").json() == {"received": len(blob), "complete": True}


def test_chunked_low_then_high_upgrades_the_frame(make_client, tmp_path):
    client = make_client()
    for q in ("low", "high"):
        assert upload(client, make_blob(quality=q), quality=q).status_code == 200
    assert not (tmp_path / "m1" / "5_low").exists()
    assert (tmp_path / "m1" / "5_high" / "normals.png").exists()
    assert arrival_events(tmp_path) == ["stored", "upgraded"]


def test_chunked_low_after_high_is_acked_without_uploading(make_client, tmp_path):
    client = make_client()
    upload(client, make_blob(quality="high"), quality="high")
    low = make_blob(quality="low")
    r = start(client, low, quality="low")
    assert r.json()["ok"] is True and r.json()["quality"] == "low" and r.json()["complete"] is True
    assert (tmp_path / "m1" / "5_high" / "normals.png").exists()
    assert not (tmp_path / "m1" / "5_low").exists()
    assert arrival_events(tmp_path) == ["stored", "ignored"]


def test_changed_bytes_for_same_package_restart_from_zero(make_client):
    client = make_client()
    old = make_blob(sent_at="t1")
    uid = start(client, old).json()["upload_id"]
    put(client, uid, old, 0, 100)
    new = make_blob(sent_at="t2")  # rebuilt package: different bytes, same id
    assert start(client, new).json() == {"upload_id": uid, "received": 0, "complete": False}


def test_sha_mismatch_discards_upload(make_client, tmp_path):
    client = make_client()
    blob = make_blob()
    uid = start(client, blob, sha="0" * 64).json()["upload_id"]
    r = put(client, uid, blob, 0, len(blob))
    assert r.status_code == 409
    assert client.get(f"/uplink/{uid}").json() == {"received": 0, "complete": False}
    assert not (tmp_path / "m1" / "5_high").exists()


@pytest.mark.parametrize("bad", [
    {"mission_id": "../evil"},
    {"quality": "full"},
    {"sha256": "nothex"},
    {"total_bytes": 0},
])
def test_bad_start_rejected(make_client, bad):
    client = make_client()
    body = {"mission_id": "m1", "frame_seq": 1, "quality": "low", "total_bytes": 10, "sha256": "0" * 64, **bad}
    assert client.post("/uplink/start", json=body).status_code == 422


def test_chunked_wrong_files_for_quality_rejected(make_client, tmp_path):
    client = make_client()
    blob = make_blob(quality="low")  # only seg, but declared as high
    uid = start(client, blob, quality="high").json()["upload_id"]
    assert put(client, uid, blob, 0, len(blob)).status_code == 422
    assert not (tmp_path / "m1" / "5_high").exists()


def test_chunk_past_total_rejected(make_client):
    client = make_client()
    blob = make_blob()
    uid = start(client, blob).json()["upload_id"]
    assert client.put(f"/uplink/{uid}", params={"offset": 0}, content=blob + b"x").status_code == 422


def test_put_before_start_and_unknown_status_are_404(make_client):
    client = make_client()
    assert client.put("/uplink/nope", params={"offset": 0}, content=b"x").status_code == 404
    assert client.get("/uplink/nope").status_code == 404


def test_chunked_fail_every_injects_503_and_appends_nothing(make_client):
    client = make_client(fail_every=2)
    blob = make_blob()
    uid = start(client, blob).json()["upload_id"]              # request 1
    assert put(client, uid, blob, 0, 50).status_code == 503    # request 2: nothing appended
    assert put(client, uid, blob, 0, 50).json()["received"] == 50  # the retry works


# --- structure ------------------------------------------------------------


def arrivals(tmp_path, mission="m1"):
    lines = (tmp_path / mission / "arrivals.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_two_apps_count_injected_failures_separately(make_client):
    a, b = make_client(fail_every=2), make_client(fail_every=2)
    assert post(a, seq=1).status_code == 200
    assert post(b, seq=1).status_code == 200  # b's first request, not its second
    assert post(a, seq=2).status_code == 503
    assert post(b, seq=2).status_code == 503


def test_arrival_time_is_taken_before_the_injected_delay(make_client, tmp_path):
    import time
    from datetime import datetime

    client = make_client(delay_s=0.3)
    sent = time.time()
    assert post(client).status_code == 200
    done = time.time()
    arrived = datetime.fromisoformat(arrivals(tmp_path)[0]["arrived_at"])
    assert sent - 0.05 <= arrived.timestamp() <= sent + 0.15  # before the 0.3 s sleep
    assert done - sent >= 0.3


def test_the_best_quality_wins_whatever_the_folder_names_sort_like(make_client, tmp_path):
    """Folders sort high < low < medium by name; the lookup must go by quality."""
    from app.storage import Locks, PackageStore

    store = PackageStore(tmp_path, Locks())
    (tmp_path / "m1" / "5_medium").mkdir(parents=True)
    assert store.stored_quality("m1", 5) == "medium"
    (tmp_path / "m1" / "5_high").mkdir()
    assert store.stored_quality("m1", 5) == "high"
    assert store.covered_by("m1", 5, "medium") == "ignored"
    assert store.covered_by("m1", 5, "high") == "duplicate"
    assert store.stored_quality("m1", 6) is None
