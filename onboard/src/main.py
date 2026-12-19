"""Wires the pipeline: camera -> inference -> packager -> sender.

Each stage is a small async function that reads from one queue and writes to
the next. A stage ends by passing on `None` (end-of-stream), so a finished
recording drains through the whole pipeline and the program exits by itself.
"""

import asyncio
from asyncio import Queue
from pathlib import Path

from camera.base import Camera
from camera.replay import ReplayCamera
from camera.types import Frame
from config import CameraConfig, Settings
from utils import clock


def build_camera(cfg: CameraConfig) -> Camera:
    """Pick the camera implementation from config. Later: gazebo, v4l2."""
    if cfg.backend == "replay":
        return ReplayCamera(Path(cfg.recording_dir), speed=cfg.replay_speed)
    raise ValueError(f"unknown camera backend: {cfg.backend}")


async def camera_stage(camera: Camera, out: Queue) -> None:
    async for frame in camera.frames():
        # TODO log `frame_captured` (seq, captured_at)
        await out.put(frame)
    await out.put(None)


async def inference_stage(inp: Queue, out: Queue) -> None:
    while (frame := await inp.get()) is not None:
        # TODO run the model in the dedicated inference thread:
        #   result = await loop.run_in_executor(infer_pool, model.infer, frame.image)
        # TODO log `inference_done` (seq, ms)
        await out.put(frame)  # for now: pass the frame through unchanged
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
        frame: Frame = item
        print(frame.seq, clock.to_iso(frame.captured_at), frame.image.shape)


async def run(settings: Settings) -> None:
    # TODO log `run_start` (setup, fault, seed, config hash)
    camera = build_camera(settings.camera)

    # One queue between each pair of stages (unbounded: frames wait in memory).
    to_inference: Queue = Queue()
    to_packager: Queue = Queue()
    to_sender: Queue = Queue()

    # TaskGroup: if one stage crashes, the others are cancelled and the error
    # is raised here, instead of the program hanging with a dead stage.
    async with asyncio.TaskGroup() as tg:
        tg.create_task(camera_stage(camera, to_inference))
        tg.create_task(inference_stage(to_inference, to_packager))
        tg.create_task(packager_stage(to_packager, to_sender))
        tg.create_task(sender_stage(to_sender))

    # TODO log `run_end`


def main() -> None:
    settings = Settings()  # created once here, then passed down
    asyncio.run(run(settings))


if __name__ == "__main__":
    main()
