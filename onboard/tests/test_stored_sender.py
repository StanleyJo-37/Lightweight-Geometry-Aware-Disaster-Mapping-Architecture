import asyncio
import json
import time
from asyncio import Queue
from datetime import datetime, timezone

import httpx
import pytest
import torch
from fakegs import FakeGS, start_meta

from app.camera.types import Frame
from app.config import (
    AdaptiveQualityConfig,
    DamageFirstConfig,
    SenderConfig,
    StoreAndForwardConfig,
)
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
    """The package identity of one upload attempt (its start request)."""
    return start_meta(request)


def ack_for(request: httpx.Request) -> httpx.Response:
    meta = read_meta(request)
    return httpx.Response(
        200,
        json={"ok": True, "mission_id": meta["mission_id"],
              "frame_seq": meta["frame_seq"], "quality": meta["quality"]},
    )


def refuse(request: httpx.Request):
    raise httpx.ConnectError("down", request=request)


async def run_sender(
    tmp_path, handler=None, n=3, mission_id="m1", level=Quality.HIGH, chunk_bytes=16384,
    hook=None, inp=None, on_sender=None, **cfg
):
    """Runs a StoredSender over n frames, starting at `level`. Returns (sender, events)."""
    cfg = SenderConfig(
        store_and_forward=StoreAndForwardConfig(enabled=True, queue_dir=tmp_path / "queue"),
        retry_delay_s=0.01,
        **cfg,
    )
    gs = FakeGS(hook)
    uplink = Uplink(
        "http://gs/uplink",
        transport=httpx.MockTransport(gs.per_attempt(handler or ack_for)),
        chunk_bytes=chunk_bytes,
    )
    log = MissionLogger(tmp_path / "m.jsonl").open()
    sender = StoredSender(cfg, uplink, mission_id, log)
    sender.gs = gs
    sender._policy.level = level
    if on_sender:
        on_sender(sender)
    if inp is None:  # otherwise the caller feeds the queue, and ends it with None
        inp = Queue()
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
    assert names(events) == [
        "queued", "frame_started", "upload_start", "send_attempt", "ack", "upload_complete",
    ]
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

# Fast timings. The huge step-up threshold keeps the level down once it dropped.
ADAPTIVE = AdaptiveQualityConfig(
    enabled=True, tick_s=0.01, step_down_wait_s=0.3, step_up_min_frames=1000
)


def slow_first_start():
    """A handler where the first new frame sent at high takes 1 s to get going."""
    state = {"slow": True}

    async def handler(request: httpx.Request) -> httpx.Response:
        meta = read_meta(request)
        if state["slow"] and (meta["quality"], meta["kind"]) == ("high", "quick"):
            state["slow"] = False
            await asyncio.sleep(1.0)
        return ack_for(request)

    return handler


def acks(events) -> list[tuple]:
    return [(e["seq"], e["quality"], e["kind"]) for e in events if e["event"] == "ack"]


def of(events, name) -> list[dict]:
    return [e for e in events if e["event"] == name]


async def test_a_long_wait_lowers_the_quality_and_upgrades_follow(tmp_path):
    _, events = await run_sender(tmp_path, slow_first_start(), n=4, adaptive_quality=ADAPTIVE)
    changes = of(events, "level_change")
    assert [(c["old"], c["new"], c["reason"]) for c in changes] == [
        ("high", "medium", "wait_2s"), ("medium", "low", "wait_2s"),
    ]
    assert all(c["oldest_wait_s"] >= 0.3 and c["estimate_bps"] is None for c in changes)
    # Frame 0 was stuck at high when the level dropped: its send is interrupted
    # (the high partial is kept as its upgrade) and it goes out again at low.
    interrupted = of(events, "upload_interrupted")
    assert [(e["seq"], e["quality"], e["kept"]) for e in interrupted] == [(0, "high", True)]
    quick = [a for a in acks(events) if a[2] == "quick"]
    assert quick == [(s, "low", "quick") for s in range(4)]
    assert sorted(a for a in acks(events) if a[2] == "upgrade") == [
        (s, "high", "upgrade") for s in range(4)
    ]
    assert packages_left(tmp_path) == []


async def test_flag_off_sends_everything_high_even_with_a_long_wait(tmp_path):
    _, events = await run_sender(tmp_path, slow_first_start(), n=2)
    assert acks(events) == [(s, "high", "quick") for s in range(2)]
    assert "level_change" not in names(events)


async def test_a_fast_link_steps_up_after_enough_frames_one_level_at_a_time(tmp_path):
    cfg = AdaptiveQualityConfig(enabled=True, tick_s=0.01, step_up_min_frames=4)
    _, events = await run_sender(
        tmp_path, n=6, level=Quality.MEDIUM, adaptive_quality=cfg
    )
    changes = of(events, "level_change")
    assert [(c["old"], c["new"], c["reason"]) for c in changes] == [("medium", "high", "fits_up")]
    assert changes[0]["estimate_bps"] > 0
    quick = [a for a in acks(events) if a[2] == "quick"]
    assert quick == [(s, "medium", "quick") for s in range(4)] + [(s, "high", "quick") for s in (4, 5)]
    assert sorted(a for a in acks(events) if a[2] == "upgrade") == [
        (s, "high", "upgrade") for s in range(4)
    ]


async def test_a_level_change_during_a_send_does_not_lose_the_high_version(tmp_path):
    box = []

    def handler(request):
        box[0]._policy.level = Quality.HIGH  # the link recovered while medium was in flight
        return ack_for(request)

    _, events = await run_sender(
        tmp_path, handler, n=1, level=Quality.MEDIUM, on_sender=box.append
    )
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
    _, events = await run_sender(tmp_path, n=0)
    assert acks(events) == [(7, "high", "upgrade")]


async def test_a_failed_chunk_resumes_from_where_it_got_to(tmp_path):
    state = {"puts": 0}

    def hook(request):
        if request.method == "PUT":
            state["puts"] += 1
            if state["puts"] == 3:
                raise httpx.ReadTimeout("no progress", request=request)

    sender, events = await run_sender(tmp_path, n=1, chunk_bytes=2048, hook=hook)
    assert [e["reason"] for e in of(events, "send_failed")] == ["ReadTimeout"]
    resumed = of(events, "upload_resumed")
    assert [(e["seq"], e["quality"], e["offset"]) for e in resumed] == [(0, "high", 2 * 2048)]
    offsets = [o for _, o, _ in sender.gs.chunks]
    assert offsets.count(0) == 1 and (0, "high") in sender.gs.stored  # nothing sent twice


async def test_an_upgrade_pauses_for_a_new_frame_and_resumes_from_the_same_offset(tmp_path):
    old = DiskQueue(tmp_path / "queue")
    old.put(make_item(7)[1], "old-mission")
    old.promote_to_upgrade(old.next("quick"))
    old.close()

    inp: Queue = Queue()
    state = {"puts": 0}

    def hook(request):
        if request.method == "PUT":
            state["puts"] += 1
            if state["puts"] == 3:  # a new frame arrives while the upgrade is running
                inp.put_nowait(make_item(0))
                inp.put_nowait(None)

    sender, events = await run_sender(tmp_path, chunk_bytes=2048, hook=hook, inp=inp)
    paused = of(events, "upload_paused")
    assert [(e["seq"], e["kind"]) for e in paused] == [(7, "upgrade")]
    resumed = of(events, "upload_resumed")
    assert [(e["seq"], e["offset"]) for e in resumed] == [(7, paused[0]["offset"])]
    assert paused[0]["offset"] >= 3 * 2048
    # The new frame went first; the upgrade finished afterwards without resending anything.
    assert acks(events) == [(0, "high", "quick"), (7, "high", "upgrade")]
    upgrade_offsets = [o for uid, o, _ in sender.gs.chunks if uid == "old-mission.7.high"]
    assert upgrade_offsets == sorted(set(upgrade_offsets))
    assert packages_left(tmp_path, "old-mission") == []


async def test_a_step_down_keeps_the_high_partial_as_the_frames_upgrade(tmp_path):
    box, state = [], {"puts": 0}

    def hook(request):
        if request.method == "PUT":
            state["puts"] += 1
            if state["puts"] == 3:
                box[0]._policy.level = Quality.MEDIUM  # the policy stepped down

    sender, events = await run_sender(
        tmp_path, n=1, chunk_bytes=2048, hook=hook, on_sender=box.append
    )
    interrupted = of(events, "upload_interrupted")
    assert [(e["quality"], e["kept"]) for e in interrupted] == [("high", True)]
    assert acks(events) == [(0, "medium", "quick"), (0, "high", "upgrade")]
    resumed = of(events, "upload_resumed")
    assert [(e["quality"], e["kind"], e["offset"]) for e in resumed] == [
        ("high", "upgrade", interrupted[0]["offset"])
    ]
    high = [o for uid, o, _ in sender.gs.chunks if uid == "m1.0.high"]
    assert high == sorted(set(high))  # the upgrade did not resend the partial's bytes


async def test_a_step_down_from_medium_to_low_discards_the_medium_partial(tmp_path):
    box, state = [], {"puts": 0}

    def hook(request):
        if request.method == "PUT":
            state["puts"] += 1
            if state["puts"] == 2:
                box[0]._policy.level = Quality.LOW

    sender, events = await run_sender(
        tmp_path, n=1, level=Quality.MEDIUM, chunk_bytes=2048, hook=hook, on_sender=box.append
    )
    assert [(e["quality"], e["kept"]) for e in of(events, "upload_interrupted")] == [("medium", False)]
    assert acks(events) == [(0, "low", "quick"), (0, "high", "upgrade")]
    assert (0, "medium") not in sender.gs.stored
    assert of(events, "upload_resumed") == []  # the high upgrade started from zero


async def test_frame_started_logs_the_wait_and_the_level(tmp_path):
    _, events = await run_sender(tmp_path, n=2, level=Quality.MEDIUM)
    started = of(events, "frame_started")
    assert [(e["seq"], e["level"]) for e in started] == [(0, "medium"), (1, "medium")]
    assert all(e["wait_s"] >= 0 and e["queued_at"].endswith("Z") for e in started)


async def test_upload_complete_logs_bytes_active_time_and_speed(tmp_path):
    _, events = await run_sender(tmp_path, n=1)
    done = of(events, "upload_complete")[0]
    assert done["bytes"] > 0 and done["active_s"] > 0 and done["speed_bps"] > 0


# --- damage first -------------------------------------------------------

@pytest.mark.parametrize("enabled, expected", [(True, [2, 3, 1]), (False, [1, 2, 3])])
async def test_a_backlog_goes_out_most_damaged_first_only_when_enabled(
    tmp_path, enabled, expected
):
    # Frames an earlier run left behind: a backlog that is there from the start.
    old = DiskQueue(tmp_path / "queue")
    for seq, score in [(1, 0.1), (2, 0.9), (3, 0.5)]:
        packages = make_item(seq)[1]
        for package in packages.values():
            package.meta["damage"] = {**package.meta["damage"], "score": score}
        old.put(packages, "m1")
    old.close()
    _, events = await run_sender(
        tmp_path, ack_for, n=0, level=Quality.LOW,
        damage_first=DamageFirstConfig(enabled=enabled),
    )
    assert acks(events) == [(s, "low", "quick") for s in expected] + [
        (s, "high", "upgrade") for s in expected
    ]
