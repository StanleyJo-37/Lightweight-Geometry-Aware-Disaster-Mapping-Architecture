"""Wires the pipeline: camera -> inference -> packager -> sender.

Each stage is a small async function that reads from one queue and writes to
the next. A stage ends by passing on `None` (end-of-stream), so a finished
recording drains through the whole pipeline and the program exits by itself.
"""

import asyncio
from asyncio import Queue
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from onboard.src.onboard.camera.base import Camera
from onboard.src.onboard.camera.replay import ReplayCamera
from onboard.src.onboard.camera.types import Frame
from onboard.src.onboard.inference.base import Inference, InferenceResult
from onboard.src.onboard.inference.fake import FakeInference
from onboard.src.onboard.config import CameraConfig, InferenceConfig, Settings, config_hash
from onboard.src.onboard.utils import clock
from onboard.src.onboard.utils.logging import MissionLogger
from onboard.src.onboard.factory.lifespan import setup_manager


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


async def camera_stage(camera: Camera, out: Queue, log: MissionLogger) -> int:
    """Returns the number of frames the camera produced."""
    count = 0
    async for frame in camera.frames():
        log.frame_captured(frame.seq, frame.captured_at)
        count += 1
        await out.put(frame)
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


async def packager_stage(inp: Queue, out: Queue) -> None:
    while (item := await inp.get()) is not None:
        # TODO damage summary + score, three quality levels, PNG encoding
        # TODO log `packaged` (seq, ms, bytes per level)
        await out.put(item)
    await out.put(None)


async def sender_stage(inp: Queue) -> None:
    while (item := await inp.get()) is not None:
        # TODO S1: POST once, drop on failure. Later: disk queue, lanes, policy.
        # TODO log `send_attempt` / `ack` / `send_failed`
        frame, result = item
        classes = torch.unique(result.seg).tolist()
        print(frame.seq, clock.to_iso(frame.captured_at), frame.image.shape, "classes:", classes)


async def run(settings: Settings) -> None:
    # One folder per mission, named by start time, so missions never mix.
    mission_dir = Path(settings.log.dir) / clock.now().strftime("%Y%m%dT%H%M%SZ")
    log = MissionLogger(mission_dir / "mission.jsonl").open()
    try:
        await run_mission(settings, log)
    finally:
        log.close()


async def run_mission(settings: Settings, log: MissionLogger) -> None:
    log.mission_start(config_hash(settings), settings.model_dump(mode="json"))
    started = clock.monotonic()
    camera = build_camera(settings.camera)
    model = build_inference(settings.inference)

    # One queue between each pair of stages (unbounded: frames wait in memory).
    to_inference: Queue = Queue()
    to_packager: Queue = Queue()
    to_sender: Queue = Queue()

    # TaskGroup: if one stage crashes, the others are cancelled and the error
    # is raised here, instead of the program hanging with a dead stage.
    # One worker thread for inference: frames are processed one at a time, in order.
    with ThreadPoolExecutor(max_workers=1) as pool:
        async with asyncio.TaskGroup() as tg:
            camera_task = tg.create_task(camera_stage(camera, to_inference, log))
            tg.create_task(inference_stage(to_inference, to_packager, model, pool, log))
            tg.create_task(packager_stage(to_packager, to_sender))
            tg.create_task(sender_stage(to_sender))

    log.mission_end(camera_task.result(), clock.monotonic() - started)


async def main() -> None:
    settings = Settings()  # created once here, then passed down
    lifespan = setup_manager()
    async with lifespan.run() as states:
        asyncio.run(run(settings, states))


if __name__ == "__main__":
    main()
