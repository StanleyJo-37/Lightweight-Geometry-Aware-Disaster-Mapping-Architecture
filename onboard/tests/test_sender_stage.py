import asyncio
import json
from asyncio import Queue
from datetime import datetime, timezone

import httpx
import pytest
import torch
from fakegs import FakeGS, start_meta

from app.camera.types import Frame
from app.config import SenderConfig
from app.inference.fake import FakeInference
from app.sender.direct import DirectSender
from app.packager.package import build_packages
from app.sender.uplink import Uplink
from app.utils.logging import MissionLogger


def make_item(seq: int):
    image = torch.zeros((640, 640, 3), dtype=torch.uint8)
    frame = Frame(seq, datetime(2026, 12, 19, 10, 0, seq, tzinfo=timezone.utc), image)
    result = FakeInference(seed=0).infer(image)
    return frame, build_packages(frame, result, {})


@pytest.fixture(scope="module")
def items():
    return [make_item(s) for s in range(3)]


def parse(request: httpx.Request) -> tuple[dict, None]:
    """The package identity of one upload attempt (its start request)."""
    return start_meta(request), None


async def run_stage(tmp_path, items, handler=None, gs=None):
    gs = gs or FakeGS()
    uplink = Uplink(
        "http://gs/uplink",
        transport=httpx.MockTransport(gs.per_attempt(handler or ack_for)),
    )
    log = MissionLogger(tmp_path / "m.jsonl").open()
    q: Queue = Queue()
    for item in items:
        await q.put(item)
    await q.put(None)
    await asyncio.wait_for(DirectSender(SenderConfig(), uplink, "m1", log).run(q), timeout=5)
    log.close()
    await uplink.aclose()
    lines = (tmp_path / "m.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def ack_for(request: httpx.Request) -> httpx.Response:
    meta, _ = parse(request)
    return httpx.Response(
        200, json={"ok": True, "mission_id": meta["mission_id"],
                   "frame_seq": meta["frame_seq"], "quality": meta["quality"]},
    )


async def test_success_logs_attempt_then_ack_for_each_frame(tmp_path, items):
    events = await run_stage(tmp_path, items, ack_for)
    assert [(e["event"], e["seq"]) for e in events] == [
        ("send_attempt", 0), ("ack", 0),
        ("send_attempt", 1), ("ack", 1),
        ("send_attempt", 2), ("ack", 2),
    ]
    ack = events[1]
    assert ack["quality"] == "high" and ack["kind"] == "quick"
    assert ack["bytes"] == items[0][1]["high"].size
    assert ack["latency_ms"] >= 0


async def test_sends_only_the_high_package_in_order_with_full_meta(tmp_path, items):
    gs = FakeGS()
    await run_stage(tmp_path, items, gs=gs)
    assert list(gs.stored) == [(0, "high"), (1, "high"), (2, "high")]
    for (seq, _), meta in gs.stored.items():
        assert gs.stored_files[(seq, "high")] == {"seg", "depth", "normals"}
        assert meta["quality"] == "high"
        assert meta["mission_id"] == "m1"
        assert meta["kind"] == "quick"
        assert meta["sent_at"].endswith("Z")
        assert meta["captured_at"].startswith("2026-12-19T10:00:")
        assert {"score", "class_share"} <= set(meta["damage"])


@pytest.mark.parametrize(
    "error, reason",
    [
        (lambda req: httpx.ConnectError("down", request=req), "ConnectError"),
        (lambda req: httpx.ReadTimeout("slow", request=req), "ReadTimeout"),
    ],
)
async def test_transport_failure_is_logged_and_the_frame_is_dropped(tmp_path, items, error, reason):
    def handler(request):
        raise error(request)

    events = await run_stage(tmp_path, items, handler)
    assert [e["event"] for e in events] == ["send_attempt", "send_failed", "frame_lost"] * 3
    assert all(e["reason"] == reason for e in events if e["event"] == "send_failed")
    assert not any(e["event"] == "ack" for e in events)


async def test_one_failure_does_not_stop_later_frames(tmp_path, items):
    def handler(request):
        meta, _ = parse(request)
        return httpx.Response(503) if meta["frame_seq"] == 1 else ack_for(request)

    events = await run_stage(tmp_path, items, handler)
    outcomes = [(e["event"], e["seq"]) for e in events if e["event"] != "send_attempt"]
    assert outcomes == [("ack", 0), ("send_failed", 1), ("frame_lost", 1), ("ack", 2)]
    failed = next(e for e in events if e["event"] == "send_failed")
    assert failed["reason"] == "HTTPStatusError"


async def test_a_wrong_ack_counts_as_failed(tmp_path, items):
    def wrong_ack(request):
        if request.method == "PUT":
            return httpx.Response(
                200, json={"complete": True, "ok": True, "frame_seq": 99, "quality": "high"}
            )

    events = await run_stage(tmp_path, items[:1], gs=FakeGS(wrong_ack))
    assert [e["event"] for e in events] == ["send_attempt", "send_failed", "frame_lost"]


async def test_stage_ends_on_empty_stream(tmp_path):
    assert await run_stage(tmp_path, [], ack_for) == []


async def test_every_failed_frame_is_logged_as_lost_with_its_reason(tmp_path, items):
    def handler(request):
        meta, _ = parse(request)
        return httpx.Response(503) if meta["frame_seq"] == 1 else ack_for(request)

    events = await run_stage(tmp_path, items, handler)
    lost = [e for e in events if e["event"] == "frame_lost"]
    assert [e["seq"] for e in lost] == [1]
    assert lost[0]["reason"] == "HTTPStatusError"
    assert lost[0]["quality"] == "high" and lost[0]["bytes"] == items[1][1]["high"].size


async def test_no_frame_is_lost_when_every_send_succeeds(tmp_path, items):
    events = await run_stage(tmp_path, items, ack_for)
    assert not any(e["event"] == "frame_lost" for e in events)
