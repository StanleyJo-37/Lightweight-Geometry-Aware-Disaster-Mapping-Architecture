import asyncio
import json
import re
import time
from asyncio import Queue
from datetime import datetime, timezone

import httpx
import pytest
import torch

from app.camera.types import Frame
from app.config import AdaptiveQualityConfig, SenderConfig, StoreAndForwardConfig
from app.inference.fake import FakeInference
from app.packager.package import Quality, build_packages
from app.sender.queue import DiskQueue
from app.sender.stored import StoredSender
from app.sender.uplink import Uplink
from app.utils.logging import MissionLogger


def make_item(seq: int):
    image = torch.zeros((640, 640, 3), dtype=torch.uint8)
    frame = Frame(seq, datetime(2026, 12, 19, 10, 0, seq, tzinfo=timezone.utc), image)
    return frame, build_packages(frame, FakeInference(seed=0).infer(image), {})


def read_meta(request: httpx.Request) -> dict:
    body = request.read()
    return json.loads(re.search(rb'name="meta"\r\n\r\n(.*?)\r\n--', body, re.S).group(1))


def ack_for(request: httpx.Request) -> httpx.Response:
    meta = read_meta(request)
    return httpx.Response(
        200,
        json={"ok": True, "mission_id": meta["mission_id"],
              "frame_seq": meta["frame_seq"], "quality": meta["quality"]},
    )


def refuse(request: httpx.Request):
    raise httpx.ConnectError("down", request=request)


async def run_sender(tmp_path, handler, n=3, mission_id="m1", level=Quality.HIGH, **cfg):
    """Runs a StoredSender over n frames, starting at `level`. Returns (sender, events)."""
    cfg = SenderConfig(
        store_and_forward=StoreAndForwardConfig(enabled=True, queue_dir=tmp_path / "queue"),
        retry_delay_s=0.01,
        **cfg,
    )
    uplink = Uplink("http://gs/uplink", transport=httpx.MockTransport(handler))
    log = MissionLogger(tmp_path / "m.jsonl").open()
    sender = StoredSender(cfg, uplink, mission_id, log)
    sender._policy.level = level
    inp: Queue = Queue()
    for seq in range(n):
        await inp.put(make_item(seq))
    await inp.put(None)
    await asyncio.wait_for(sender.run(inp), timeout=10)
    log.close()
    await uplink.aclose()
    lines = (tmp_path / "m.jsonl").read_text().splitlines()
    return sender, [json.loads(line) for line in lines]


def names(events) -> list[str]:
    """Event names, without the periodic queue_stats noise."""
    return [e["event"] for e in events if e["event"] != "queue_stats"]


def packages_left(tmp_path, mission_id="m1") -> list:
    folder = tmp_path / "queue" / mission_id
    return list(folder.glob("*")) if folder.exists() else []


async def test_every_frame_is_queued_then_acked_and_the_queue_is_empty(tmp_path):
    sender, events = await run_sender(tmp_path, ack_for)
    assert names(events).count("queued") == 3
    assert names(events).count("ack") == 3
    assert "send_failed" not in names(events)
    assert packages_left(tmp_path) == []
    assert sender.undelivered == 0


async def test_queued_is_logged_before_the_ack_of_the_same_frame(tmp_path):
    _, events = await run_sender(tmp_path, ack_for, n=1)
    assert names(events) == ["queued", "send_attempt", "ack"]
    queued = next(e for e in events if e["event"] == "queued")
    assert queued["quality"] == "high" and queued["kind"] == "quick"


async def test_frames_are_delivered_in_order(tmp_path):
    seen = []

    def handler(request):
        seen.append(read_meta(request)["frame_seq"])
        return ack_for(request)

    await run_sender(tmp_path, handler, n=5)
    assert seen == [0, 1, 2, 3, 4]


async def test_a_failing_link_loses_nothing_once_it_recovers(tmp_path):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] <= 4:
            raise httpx.ConnectError("down", request=request)
        return ack_for(request)

    sender, events = await run_sender(tmp_path, handler)
    assert names(events).count("send_failed") == 4
    assert names(events).count("ack") == 3
    assert packages_left(tmp_path) == []
    assert sender.undelivered == 0


async def test_server_errors_are_retried_too(tmp_path):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(503) if calls["n"] == 1 else ack_for(request)

    _, events = await run_sender(tmp_path, handler, n=1)
    failed = [e for e in events if e["event"] == "send_failed"]
    assert [e["reason"] for e in failed] == ["HTTPStatusError"]
    assert names(events).count("ack") == 1


async def test_a_lost_ack_is_resent_and_stored_once_by_the_receiver(tmp_path):
    stored: set[tuple] = set()
    first = {"seen": False}

    def handler(request):
        meta = read_meta(request)
        stored.add((meta["mission_id"], meta["frame_seq"], meta["quality"]))
        if not first["seen"]:
            first["seen"] = True
            raise httpx.ReadTimeout("ack lost", request=request)
        return ack_for(request)

    _, events = await run_sender(tmp_path, handler, n=2)
    assert stored == {("m1", 0, "high"), ("m1", 1, "high")}
    assert names(events).count("send_attempt") == 3  # frame 0 was sent twice
    assert packages_left(tmp_path) == []


async def test_drain_timeout_keeps_the_packages_on_disk(tmp_path):
    sender, events = await run_sender(tmp_path, refuse, drain_timeout_s=0.3)
    assert "ack" not in names(events)
    timeout = [e for e in events if e["event"] == "drain_timeout"]
    assert [e["remaining"] for e in timeout] == [3]
    assert sender.undelivered == 3
    assert len(packages_left(tmp_path)) == 3


async def test_drain_timeout_is_not_logged_when_everything_was_sent(tmp_path):
    _, events = await run_sender(tmp_path, ack_for, drain_timeout_s=0.3)
    assert "drain_timeout" not in names(events)


async def test_entries_left_by_an_earlier_run_are_sent_with_their_own_mission_id(tmp_path):
    # An earlier run died with one package still queued.
    old = DiskQueue(tmp_path / "queue")
    old.put(make_item(7)[1], "old-mission")
    old.close()

    seen = []

    def handler(request):
        meta = read_meta(request)
        seen.append((meta["mission_id"], meta["frame_seq"]))
        return ack_for(request)

    await run_sender(tmp_path, handler, n=1, mission_id="new-mission")
    assert ("old-mission", 7) in seen
    assert ("new-mission", 0) in seen
    assert packages_left(tmp_path, "old-mission") == []


async def test_a_disk_failure_stops_the_sender_and_still_closes_the_queue(tmp_path, monkeypatch):
    def broken_put(self, packages, mission_id):
        raise OSError("disk full")

    monkeypatch.setattr(DiskQueue, "put", broken_put)
    with pytest.raises(ExceptionGroup) as info:
        await run_sender(tmp_path, ack_for)
    assert info.group_contains(OSError)


async def test_a_last_frame_stored_while_the_queue_looked_empty_is_still_sent(
    tmp_path, monkeypatch
):
    # The drain finds the queue empty, and only then the last frame is stored.
    original = DiskQueue.next
    first = True

    def slow_next(self, *args):
        nonlocal first
        entry = original(self, *args)
        if first:
            first = False
            while self.count() == 0:
                time.sleep(0.01)
            time.sleep(0.1)  # time for the intake to finish as well
        return entry

    monkeypatch.setattr(DiskQueue, "next", slow_next)
    _, events = await run_sender(tmp_path, ack_for, n=1)
    assert names(events).count("ack") == 1
    assert packages_left(tmp_path) == []


async def test_empty_stream_ends_cleanly(tmp_path):
    sender, events = await run_sender(tmp_path, ack_for, n=0)
    assert names(events) == []
    assert sender.undelivered == 0


def stats(events) -> list[dict]:
    return [e for e in events if e["event"] == "queue_stats"]


async def test_queue_stats_are_logged_periodically_while_the_link_is_down(tmp_path):
    _, events = await run_sender(
        tmp_path, refuse, drain_timeout_s=0.5, stats_interval_s=0.1
    )
    s = stats(events)
    assert len(s) >= 4  # about every 0.1 s over the 0.5 s drain, plus the last one
    # The first snapshot may come before intake has queued everything.
    assert s[-1]["frames"] == 3 and s[-1]["bytes"] > 0
    assert [e["frames"] for e in s] == sorted(e["frames"] for e in s)


async def test_last_queue_stats_shows_an_empty_queue_after_a_clean_run(tmp_path):
    _, events = await run_sender(tmp_path, ack_for, stats_interval_s=0.05)
    last = stats(events)[-1]
    assert (last["frames"], last["bytes"]) == (0, 0)


async def test_queue_stats_stop_when_the_sender_finishes(tmp_path):
    _, events = await run_sender(tmp_path, ack_for, n=1, stats_interval_s=0.05)
    assert events[-1]["event"] == "queue_stats"
    assert len(stats(events)) < 20


# --- adaptive quality ---------------------------------------------------

# Fast timings, but long enough for the first send to start before the level drops.
# The long step up keeps the level down after that.
ADAPTIVE = AdaptiveQualityConfig(
    enabled=True, tick_s=0.01, step_down_after_s=0.3, step_up_after_s=60
)


async def slow_first_send(request: httpx.Request) -> httpx.Response:
    """A link where a new frame sent at high takes 1 s."""
    meta = read_meta(request)
    if (meta["quality"], meta["kind"]) == ("high", "quick"):
        await asyncio.sleep(1.0)
    return ack_for(request)


def acks(events) -> list[tuple]:
    return [(e["seq"], e["quality"], e["kind"]) for e in events if e["event"] == "ack"]


async def test_a_backlog_lowers_the_quality_and_upgrades_follow(tmp_path):
    _, events = await run_sender(tmp_path, slow_first_send, n=4, adaptive_quality=ADAPTIVE)
    changes = [e for e in events if e["event"] == "level_change"]
    assert [(c["old"], c["new"], c["reason"]) for c in changes] == [
        ("high", "medium", "backlog"), ("medium", "low", "backlog"),
    ]
    assert acks(events) == [
        (0, "high", "quick"),  # already being sent when the level dropped
        (1, "low", "quick"), (2, "low", "quick"), (3, "low", "quick"),
        (1, "high", "upgrade"), (2, "high", "upgrade"), (3, "high", "upgrade"),
    ]
    assert packages_left(tmp_path) == []


async def test_flag_off_sends_everything_high_even_with_a_backlog(tmp_path):
    _, events = await run_sender(tmp_path, slow_first_send, n=2)
    assert acks(events) == [(s, "high", "quick") for s in range(2)]
    assert "level_change" not in names(events)


async def test_an_empty_queue_raises_the_quality_again(tmp_path):
    async def slow_upgrade(request):
        if read_meta(request)["kind"] == "upgrade":
            await asyncio.sleep(1.0)  # keeps the run alive while no new frame waits
        return ack_for(request)

    cfg = AdaptiveQualityConfig(enabled=True, tick_s=0.01, step_up_after_s=0.3)
    _, events = await run_sender(
        tmp_path, slow_upgrade, n=1, level=Quality.MEDIUM, adaptive_quality=cfg
    )
    change = next(e for e in events if e["event"] == "level_change")
    assert (change["old"], change["new"], change["reason"]) == ("medium", "high", "empty")


async def test_a_level_change_during_a_send_does_not_lose_the_high_version(tmp_path, monkeypatch):
    policies = []
    original = StoredSender.__init__

    def spy(self, *args, **kwargs):
        original(self, *args, **kwargs)
        policies.append(self._policy)

    monkeypatch.setattr(StoredSender, "__init__", spy)

    def handler(request):
        policies[0].level = Quality.HIGH  # the link recovered while medium was in flight
        return ack_for(request)

    _, events = await run_sender(tmp_path, handler, n=1, level=Quality.MEDIUM)
    assert acks(events) == [(0, "medium", "quick"), (0, "high", "upgrade")]


async def test_failed_sends_stay_in_their_lane_until_delivered(tmp_path):
    seen = []

    def flaky(request):
        meta = read_meta(request)
        seen.append((meta["quality"], meta["kind"]))
        if len(seen) in (1, 3):  # the first try of each lane fails
            raise httpx.ConnectError("down", request=request)
        return ack_for(request)

    await run_sender(tmp_path, flaky, n=1, level=Quality.LOW)
    assert seen == [("low", "quick")] * 2 + [("high", "upgrade")] * 2
    assert packages_left(tmp_path) == []


async def test_upgrades_left_by_an_earlier_run_are_sent_even_with_the_flag_off(tmp_path):
    old = DiskQueue(tmp_path / "queue")
    old.put(make_item(7)[1], "old-mission")
    old.promote_to_upgrade(old.next("quick"))
    old.close()
    _, events = await run_sender(tmp_path, ack_for, n=0)
    assert acks(events) == [(7, "high", "upgrade")]
