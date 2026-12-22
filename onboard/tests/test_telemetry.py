import asyncio
import json
from contextlib import suppress
from asyncio import Queue
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
import torch

from app.camera.base import Camera
from app.camera.types import Frame
from app.inference.fake import FakeInference
from app.main import build_telemetry, camera_stage, telemetry_task
from app.config import CameraConfig, TelemetryConfig
from app.packager.package import build_packages
from app.telemetry.base import NoTelemetry, Position, PositionBuffer
from app.telemetry.mavsdk_px4 import MavsdkTelemetry
from app.telemetry.replay import ReplayTelemetry
from app.utils.logging import MissionLogger

T0 = datetime(2026, 12, 19, 10, 0, 0, tzinfo=timezone.utc)


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def pos(lon: float) -> Position:
    return Position(0.0, lon, 60.0, 90.0)


def frame(seq=0, t=0.0, position=None) -> Frame:
    return Frame(seq, at(t), torch.zeros((640, 640, 3), dtype=torch.uint8), position)


# --- PositionBuffer ---------------------------------------------------------

def test_buffer_returns_the_sample_closest_in_time():
    buf = PositionBuffer()
    buf.add(at(0.0), pos(0.0))
    buf.add(at(0.5), pos(1.0))
    buf.add(at(1.0), pos(2.0))
    assert buf.at(at(0.6), 2.0) == pos(1.0)
    assert buf.at(at(0.8), 2.0) == pos(2.0)
    assert buf.at(at(0.25), 2.0) in (pos(0.0), pos(1.0))  # a tie: either neighbour is fine


def test_buffer_before_the_first_and_after_the_last_sample():
    buf = PositionBuffer()
    buf.add(at(1.0), pos(1.0))
    buf.add(at(2.0), pos(2.0))
    assert buf.at(at(0.5), 2.0) == pos(1.0)
    assert buf.at(at(2.5), 2.0) == pos(2.0)


def test_a_stale_position_is_not_used():
    buf = PositionBuffer()
    buf.add(at(0.0), pos(0.0))
    assert buf.at(at(1.9), 2.0) == pos(0.0)
    assert buf.at(at(2.1), 2.0) is None


def test_empty_buffer_has_no_position():
    buf = PositionBuffer()
    assert buf.at(at(0.0), 2.0) is None and buf.latest() is None


def test_buffer_drops_samples_older_than_keep_s_and_tracks_latest():
    buf = PositionBuffer(keep_s=1.0)
    for i in range(5):
        buf.add(at(i * 0.5), pos(i))
    assert buf.latest() == pos(4)
    assert buf.at(at(0.0), 0.1) is None  # sample 0 is gone
    assert buf.at(at(1.5), 0.1) == pos(3)


# --- replay ------------------------------------------------------------------

def write_recording(tmp_path, entries):
    (tmp_path / "index.jsonl").write_text("\n".join(json.dumps(e) for e in entries) + "\n")
    return tmp_path


def test_replay_looks_positions_up_by_frame_number(tmp_path):
    rec = write_recording(tmp_path, [
        {"seq": 0, "offset_s": 0.0, "file": "a.png",
         "position": {"lat": 1.0, "lon": 2.0, "alt_m": 60.0, "heading_deg": 90.0}},
        {"seq": 1, "offset_s": 0.5, "file": "b.png"},  # no position saved
    ])
    telemetry = ReplayTelemetry(rec)
    assert telemetry.position_for(frame(0, t=99.0)) == Position(1.0, 2.0, 60.0, 90.0)
    assert telemetry.position_for(frame(1)) is None
    assert telemetry.position_for(frame(7)) is None


def test_replay_reads_the_dummy_recording():
    telemetry = ReplayTelemetry("recordings/dummy")
    p = telemetry.position_for(frame(1))
    assert (p.lat, p.alt_m, p.heading_deg) == (0.0, 60.0, 90.0)


# --- mavsdk ------------------------------------------------------------------

class FakeMavsdk:
    """Stands in for mavsdk.asyncio.Mavsdk."""

    def __init__(self, autopilot=True):
        self.connected_to = None
        self.closed = False
        self._autopilot = autopilot

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        self.closed = True

    async def add_any_connection(self, url):
        self.connected_to = url

    async def first_autopilot(self, timeout_s):
        return object() if self._autopilot else None


class FakeTelemetry:
    """Stands in for TelemetryAsync: a couple of samples, then waits."""

    def __init__(self, system, positions, headings):
        self._positions, self._headings = positions, headings

    async def subscribe_heading(self):
        for deg in self._headings:
            yield SimpleNamespace(heading_deg=deg)
        await asyncio.Event().wait()

    async def subscribe_position(self):
        await asyncio.sleep(0.01)  # the heading arrives first
        for lat, lon, rel, abs_ in self._positions:
            yield SimpleNamespace(
                latitude_deg=lat, longitude_deg=lon,
                relative_altitude_m=rel, absolute_altitude_m=abs_,
            )
        await asyncio.Event().wait()


NAN = float("nan")


async def run_for(telemetry, seconds=0.1):
    task = asyncio.create_task(telemetry.run())
    await asyncio.sleep(seconds)
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task  # let it clean up


def mavsdk_telemetry(positions, headings=(45.0,), mavsdk=None, **kw):
    mavsdk = mavsdk or FakeMavsdk()
    return mavsdk, MavsdkTelemetry(
        "udp://:14540",
        mavsdk_factory=lambda: mavsdk,
        telemetry_factory=lambda system: FakeTelemetry(system, positions, headings),
        **kw,
    )


async def test_mavsdk_connects_and_tags_frames_with_the_latest_position():
    mavsdk, telemetry = mavsdk_telemetry([(-6.2, 106.8, 59.5, 80.0)])
    assert telemetry.position_for(frame()) is None  # nothing received yet
    await run_for(telemetry)
    assert mavsdk.connected_to == "udp://:14540"
    assert mavsdk.closed  # the connection is released when the task is cancelled
    p = telemetry.position_for(Frame(0, datetime.now(timezone.utc), torch.zeros(1)))
    assert p == Position(-6.2, 106.8, 59.5, 45.0)


async def test_mavsdk_skips_samples_without_a_fix_and_falls_back_to_absolute_altitude():
    _, telemetry = mavsdk_telemetry([(NAN, NAN, NAN, NAN), (1.0, 2.0, NAN, 80.0)])
    await run_for(telemetry)
    p = telemetry.position_for(Frame(0, datetime.now(timezone.utc), torch.zeros(1)))
    assert p == Position(1.0, 2.0, 80.0, 45.0)


async def test_mavsdk_heading_nan_means_unknown():
    _, telemetry = mavsdk_telemetry([(1.0, 2.0, 60.0, 80.0)], headings=(NAN,))
    await run_for(telemetry)
    p = telemetry.position_for(Frame(0, datetime.now(timezone.utc), torch.zeros(1)))
    assert p.heading_deg is None


async def test_mavsdk_without_an_autopilot_raises_a_clear_error():
    _, telemetry = mavsdk_telemetry([], mavsdk=FakeMavsdk(autopilot=False))
    with pytest.raises(ConnectionError, match="no autopilot found at udp://:14540"):
        await telemetry.run()


async def test_a_failing_source_is_logged_and_does_not_raise(tmp_path):
    class Broken(NoTelemetry):
        async def run(self):
            raise ConnectionError("no PX4")

    log = MissionLogger(tmp_path / "m.jsonl").open()
    await telemetry_task(Broken(), log)
    log.close()
    event = json.loads((tmp_path / "m.jsonl").read_text().splitlines()[0])
    assert event["event"] == "telemetry_failed" and "no PX4" in event["reason"]


# --- wiring -------------------------------------------------------------------

def test_build_telemetry_picks_the_backend():
    cam = CameraConfig()
    assert isinstance(build_telemetry(TelemetryConfig(backend="none"), cam), NoTelemetry)
    assert isinstance(build_telemetry(TelemetryConfig(backend="replay"), cam), ReplayTelemetry)
    assert isinstance(build_telemetry(TelemetryConfig(backend="mavsdk"), cam), MavsdkTelemetry)


class OneFrameCamera(Camera):
    async def frames(self):
        yield frame(0)
        yield frame(1)


async def test_camera_stage_tags_frames_with_their_position(tmp_path):
    rec = write_recording(tmp_path, [
        {"seq": 0, "offset_s": 0.0, "file": "a.png",
         "position": {"lat": 1.0, "lon": 2.0, "alt_m": 60.0, "heading_deg": 90.0}},
    ])
    log = MissionLogger(tmp_path / "m.jsonl").open()
    out: Queue = Queue()
    await camera_stage(OneFrameCamera(), out, log, asyncio.Event(), ReplayTelemetry(rec))
    log.close()
    first, second = await out.get(), await out.get()
    assert first.position == {"lat": 1.0, "lon": 2.0, "alt_m": 60.0, "heading_deg": 90.0}
    assert second.position is None  # no position known for frame 1


def test_packages_carry_the_frames_position_only_when_there_is_one():
    p = {"lat": 1.0, "lon": 2.0, "alt_m": 60.0, "heading_deg": None}
    for f, expected in [(frame(position=p), p), (frame(), None)]:
        packages = build_packages(f, FakeInference(seed=0).infer(f.image), {})
        for package in packages.values():
            assert package.meta.get("position") == expected
