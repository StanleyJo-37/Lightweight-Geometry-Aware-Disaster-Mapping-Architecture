"""Wires the pipeline: camera -> inference -> packager -> sender.

Each stage is a small async function that reads from one queue and writes to
the next. A stage ends by passing on `None` (end-of-stream), so a finished
recording drains through the whole pipeline and the program exits by itself.
"""

import asyncio
from asyncio import Queue
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import signal
import sys

import httpx

from camera.base import Camera
from camera.replay import ReplayCamera
from config import CameraConfig, InferenceConfig, Settings, config_hash
from inference.base import Inference
from inference.fake import FakeInference
from sender.uplink import Uplink
from packager.package import Quality, build_packages
from utils import clock
from utils.classes import SemanticClass
from utils.logging import MissionLogger


def build_camera(cfg: CameraConfig) -> Camera:
    """Pick the camera implementation from config. Later: gazebo, v4l2."""
    if cfg.backend == "replay":
        return ReplayCamera(Path(cfg.recording_dir), speed=cfg.replay_speed)
    raise ValueError(f"unknown camera backend: {cfg.backend}")


def build_inference(cfg: InferenceConfig) -> Inference:
    """Pick the model from config. Later: the ONNX model."""
    if cfg.backend == "fake":
        return FakeInference(seed=cfg.seed)
    raise ValueError(f"unknown inference backend: {cfg.backend}")


async def camera_stage(camera: Camera, out: Queue, log: MissionLogger, stop: asyncio.Event) -> int:
    """Returns the number of frames the camera produced."""
    count = 0
    async for frame in camera.frames():
        log.frame_captured(frame.seq, frame.captured_at)
        count += 1
        await out.put(frame)
        if stop.is_set():
            break
    await out.put(None)
    return count


async def inference_stage(
    inp: Queue,
    out: Queue,
    model: Inference,
    pool: ThreadPoolExecutor,
    log: MissionLogger,
) -> None:
    loop = asyncio.get_running_loop()
    while (frame := await inp.get()) is not None:
        started = clock.monotonic()
        # The model blocks, so it runs in the dedicated inference thread.
        result = await loop.run_in_executor(pool, model.infer, frame.image)
        log.inference_done(frame.seq, (clock.monotonic() - started) * 1000)
        await out.put((frame, result))
    await out.put(None)


async def packager_stage(
    inp: Queue,
    out: Queue,
    weights: dict[SemanticClass, float],
    log: MissionLogger,
) -> None:
    loop = asyncio.get_running_loop()
    while (item := await inp.get()) is not None:
        frame, result = item
        started = clock.monotonic()
        # Resizing and PNG encoding are CPU work (~100 ms), so keep them off the event loop.
        packages = await loop.run_in_executor(None, build_packages, frame, result, weights)
        ms = (clock.monotonic() - started) * 1000
        log.packaged(frame.seq, ms, {q.value: p.size for q, p in packages.items()})
        await out.put((frame, packages))
    await out.put(None)


async def sender_stage(
    inp: Queue, uplink: Uplink, mission_id: str, log: MissionLogger
) -> None:
    """S1: send each frame's high package once, in order. On failure it is lost."""
    while (item := await inp.get()) is not None:
        # TODO later setups: disk queue, quick/upgrade lanes, adaptive level, damage-first
        frame, packages = item
        package = packages[Quality.HIGH]
        kind, lane = "quick", "quick"
        meta = {
            "mission_id": mission_id,
            **package.meta,
            "kind": kind,
            "sent_at": clock.to_iso(clock.now()),
            # TODO position (telemetry) and the sender block (queue state, links)
        }
        q = package.quality.value
        log.send_attempt(frame.seq, q, kind, lane, package.size)
        started = clock.monotonic()
        try:
            await uplink.send(package, meta)
        except httpx.HTTPError as e:
            ms = (clock.monotonic() - started) * 1000
            log.send_failed(frame.seq, q, kind, lane, package.size, ms, type(e).__name__)
        else:
            ms = (clock.monotonic() - started) * 1000
            log.ack(frame.seq, q, kind, lane, package.size, ms)


async def run(settings: Settings) -> str:
    """Returns how the mission ended: completed, signal or aborted."""
    # One folder per mission, named by start time, so missions never mix.
    name = clock.now().strftime("%Y%m%dT%H%M%SZ")
    log = MissionLogger(
        Path(settings.log.dir) / name / "mission.jsonl", console=settings.log.console
    ).open()
    try:
        return await run_mission(settings, log, settings.mission_id or name)
    finally:
        log.close()


async def run_mission(settings: Settings, log: MissionLogger, mission_id: str) -> str:
    """Runs one mission. Returns "completed", "signal" (stopped by the first
    SIGINT/SIGTERM, pipeline drained) or "aborted" (second signal, cut short)."""
    log.mission_start(config_hash(settings), settings.model_dump(mode="json"))
    started = clock.monotonic()
    camera = build_camera(settings.camera)
    model = build_inference(settings.inference)
    uplink = Uplink(settings.uplink.url, settings.uplink.timeout_s)

    # First signal: stop the camera and let the pipeline drain.
    # Second signal: give up draining and cancel this task.
    stop = asyncio.Event()
    mission_task = asyncio.current_task()

    def on_stop() -> None:
        if stop.is_set():
            mission_task.cancel()
        else:
            stop.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, on_stop)

    # One queue between each pair of stages (unbounded: frames wait in memory).
    to_inference: Queue = Queue()
    to_packager: Queue = Queue()
    to_sender: Queue = Queue()

    # TaskGroup: if one stage crashes, the others are cancelled and the error
    # is raised here, instead of the program hanging with a dead stage.
    # One worker thread for inference: frames are processed one at a time, in order.
    camera_task = None
    aborted = False
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            async with asyncio.TaskGroup() as tg:
                camera_task = tg.create_task(camera_stage(camera, to_inference, log, stop))
                tg.create_task(inference_stage(to_inference, to_packager, model, pool, log))
                tg.create_task(packager_stage(to_packager, to_sender, settings.packager.damage_weights, log))
                tg.create_task(sender_stage(to_sender, uplink, mission_id, log))
    except asyncio.CancelledError:
        # We asked for this cancel (second signal), so handle it here instead of
        # letting it escape. uncancel() tells asyncio the request was handled.
        aborted = True
        mission_task.uncancel()
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(sig)
        await uplink.aclose()

    reason = "aborted" if aborted else "signal" if stop.is_set() else "completed"
    # An aborted camera stage never reported its count.
    done = camera_task is not None and camera_task.done() and not camera_task.cancelled()
    log.mission_end(camera_task.result() if done else None, clock.monotonic() - started, reason)
    return reason


def main() -> None:
    settings = Settings()  # created once here, then passed down
    reason = asyncio.run(run(settings))
    if reason == "aborted":
        sys.exit(130)  # the usual exit code for "stopped by Ctrl-C"


if __name__ == "__main__":
    main()
