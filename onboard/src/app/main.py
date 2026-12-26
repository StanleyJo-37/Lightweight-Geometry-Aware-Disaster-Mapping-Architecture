"""Wires the pipeline: camera -> inference -> packager -> sender.

Each stage is a small async function that reads from one queue and writes to
the next. A stage ends by passing on `None` (end-of-stream), so a finished
recording drains through the whole pipeline and the program exits by itself.
"""

import asyncio
import contextlib
import dataclasses
import signal
import sys
from asyncio import Queue
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.camera.base import Camera
from app.camera.gazebo import GazeboCamera
from app.camera.replay import ReplayCamera
from app.config import (
    CameraConfig,
    InferenceConfig,
    SenderConfig,
    Settings,
    TelemetryConfig,
    config_hash,
)
from app.inference.base import Inference
from app.inference.calibrate import depth_from_altitude
from app.inference.fake import FakeInference
from app.packager.package import Quality, build_packages
from app.sender.base import Sender
from app.sender.direct import DirectSender
from app.sender.stored import StoredSender
from app.sender.uplink import Uplink
from app.telemetry.base import NoTelemetry, Telemetry
from app.telemetry.mavsdk_px4 import MavsdkTelemetry
from app.telemetry.replay import ReplayTelemetry
from app.utils import clock
from app.utils.classes import SemanticClass
from app.utils.logging import MissionLogger


def build_camera(cfg: CameraConfig) -> Camera:
    """Pick the camera implementation from config. Later: v4l2."""
    if cfg.backend == "replay":
        return ReplayCamera(Path(cfg.recording_dir), speed=cfg.replay_speed)
    if cfg.backend == "gazebo":
        return GazeboCamera(cfg.gazebo_topic, frame_interval_s=1 / cfg.fps)
    raise ValueError(f"unknown camera backend: {cfg.backend}")


def build_telemetry(cfg: TelemetryConfig, camera: CameraConfig) -> Telemetry:
    """Pick the position source from config."""
    if cfg.backend == "none":
        return NoTelemetry()
    if cfg.backend == "replay":
        return ReplayTelemetry(Path(camera.recording_dir))
    if cfg.backend == "mavsdk":
        return MavsdkTelemetry(cfg.address, cfg.keep_s, cfg.max_age_s)
    raise ValueError(f"unknown telemetry backend: {cfg.backend}")


async def telemetry_task(telemetry: Telemetry, log: MissionLogger) -> None:
    """Runs the position source beside the pipeline. If it fails the mission
    goes on, and frames just carry no position."""
    try:
        await telemetry.run()
    except Exception as e:
        log.telemetry_failed(f"{type(e).__name__}: {e}")


def build_inference(cfg: InferenceConfig) -> Inference:
    """Pick the model from config. Later: the ONNX model."""
    if cfg.backend == "fake":
        return FakeInference(seed=cfg.seed)
    if cfg.backend == "tensorrt":
        from app.inference.tensorrt import TensorRTInference

        return TensorRTInference(cfg.engine_path)
    raise ValueError(f"unknown inference backend: {cfg.backend}")


def build_sender(
    cfg: SenderConfig, mission_id: str, uplink: Uplink, log: MissionLogger
) -> Sender:
    if cfg.store_and_forward.enabled:
        return StoredSender(cfg=cfg, mission_id=mission_id, uplink=uplink, log=log)
    else:
        return DirectSender(cfg=cfg, mission_id=mission_id, uplink=uplink, log=log)


async def camera_stage(
    camera: Camera,
    out: Queue,
    log: MissionLogger,
    stop: asyncio.Event,
    telemetry: Telemetry | None = None,
) -> int:
    """Returns the number of frames the camera produced."""
    count = 0
    # aclosing: leaving the loop early must close the camera (a gazebo
    # camera unsubscribes from its topic when its generator closes).
    async with contextlib.aclosing(camera.frames()) as frames:
        async for frame in frames:
            log.frame_captured(frame.seq, frame.captured_at)
            if telemetry is not None and (position := telemetry.position_for(frame)):
                frame = dataclasses.replace(frame, position=position.to_dict())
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
    depth_from_alt: bool = False,
) -> None:
    loop = asyncio.get_running_loop()
    while (frame := await inp.get()) is not None:
        started = clock.monotonic()
        # The model blocks, so it runs in the dedicated inference thread.
        result = await loop.run_in_executor(pool, model.infer, frame.image)
        log.inference_done(frame.seq, (clock.monotonic() - started) * 1000)
        if depth_from_alt and frame.position:
            result = dataclasses.replace(
                result, depth=depth_from_altitude(result.depth, frame.position["alt_m"])
            )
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
        packages = await loop.run_in_executor(
            None, build_packages, frame, result, weights
        )
        ms = (clock.monotonic() - started) * 1000
        log.packaged(
            frame.seq, ms, {q.value: p.size for q, p in packages.items()},
            packages[Quality.HIGH].meta["damage"]["score"],
        )
        await out.put((frame, packages))
    await out.put(None)


async def run(settings: Settings) -> str:
    """Returns how the mission ended: completed, signal or aborted."""
    # One folder per mission, named by start time, so missions never mix.
    name = clock.now().strftime("%Y%m%dT%H%M%SZ")
    log = MissionLogger(
        Path(settings.log.dir) / name / "mission.jsonl", console=settings.log.console
    ).open()
    try:
        # A labelled run is named by its cell (S3-F2-seed1) plus the start time:
        # the time keeps a rerun from landing on the first run's frames, which
        # the ground station would treat as duplicates.
        run_name = settings.run.name
        default_id = f"{run_name}-{name}" if run_name else name
        return await run_mission(settings, log, settings.mission_id or default_id)
    finally:
        log.close()


async def run_mission(settings: Settings, log: MissionLogger, mission_id: str) -> str:
    """Runs one mission. Returns "completed", "signal" (stopped by the first
    SIGINT/SIGTERM, pipeline drained) or "aborted" (second signal, cut short)."""
    log.mission_start(
        config_hash(settings),
        settings.model_dump(mode="json"),
        mission_id=mission_id,
        run=settings.run.model_dump(mode="json"),
    )
    started = clock.monotonic()
    camera = build_camera(settings.camera)
    telemetry = build_telemetry(settings.telemetry, settings.camera)
    model = build_inference(settings.inference)
    uplink = Uplink(
        settings.uplink.url,
        settings.uplink.timeout_s,
        mptcp=settings.sender.multipath_tcp.enabled,
        mptcp_backup_host=settings.sender.multipath_tcp.backup_host,
    )
    sender = build_sender(settings.sender, mission_id, uplink, log)

    # First signal: stop the camera and let the pipeline drain.
    # Second signal: give up draining and cancel this task.
    stop = asyncio.Event()
    mission_task = asyncio.current_task()
    if not mission_task:
        return ""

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
    # Not part of the TaskGroup: a live source never ends by itself, and losing
    # it must not stop the mission.
    telemetry_bg = asyncio.create_task(telemetry_task(telemetry, log))
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            async with asyncio.TaskGroup() as tg:
                camera_task = tg.create_task(
                    camera_stage(camera, to_inference, log, stop, telemetry)
                )
                tg.create_task(
                    inference_stage(
                        to_inference, to_packager, model, pool, log,
                        settings.inference.depth_from_altitude,
                    )
                )
                tg.create_task(
                    packager_stage(
                        to_packager, to_sender, settings.packager.damage_weights, log
                    )
                )
                tg.create_task(sender.run(to_sender))
    except asyncio.CancelledError:
        # We asked for this cancel (second signal), so handle it here instead of
        # letting it escape. uncancel() tells asyncio the request was handled.
        aborted = True
        mission_task.uncancel()
    finally:
        telemetry_bg.cancel()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(sig)
        await uplink.aclose()

    if aborted:
        reason = "aborted"
    elif sender.undelivered:
        reason = "drain_timeout"  # ended with packages still queued on disk
    elif stop.is_set():
        reason = "signal"
    else:
        reason = "completed"
    # An aborted camera stage never reported its count.

    if camera_task:
        done = camera_task.done() and not camera_task.cancelled()
        log.mission_end(
            camera_task.result() if done else None, clock.monotonic() - started, reason
        )

    return reason


def main() -> None:
    settings = Settings()
    reason = asyncio.run(run(settings))
    if reason == "aborted":
        sys.exit(130)
    if reason == "drain_timeout":
        sys.exit(3)  # finished, but packages are still queued on disk


if __name__ == "__main__":
    main()
