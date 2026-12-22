import asyncio
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from app.camera.base import Camera
from app.camera.types import Frame
from app.utils import clock

# gz.msgs.PixelFormatType values this camera understands.
_RGB_INT8 = 3
_RGBA_INT8 = 4
_BGRA_INT8 = 5
_BGR_INT8 = 8

# Frames waiting for the pipeline. The sim publishes much faster than we pick
# frames, so this stays near empty; a full queue means the pipeline is behind
# and the oldest frame is dropped.
_QUEUE_FRAMES = 4


def decode_image(msg: Any) -> torch.Tensor:
    """A gz.msgs.Image as an (H, W, 3) uint8 RGB tensor."""
    fmt = msg.pixel_format_type
    channels = {_RGB_INT8: 3, _BGR_INT8: 3, _RGBA_INT8: 4, _BGRA_INT8: 4}.get(fmt)
    if channels is None:
        raise ValueError(f"unsupported gazebo pixel format: {fmt}")
    h, w = msg.height, msg.width
    # `step` is the byte length of one row; rows can be padded.
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, msg.step)
    pixels = rows[:, : w * channels].reshape(h, w, channels)
    if fmt in (_BGR_INT8, _BGRA_INT8):
        pixels = pixels[:, :, 2::-1]  # B,G,R(,A) -> R,G,B
    else:
        pixels = pixels[:, :, :3]
    return torch.from_numpy(np.array(pixels))  # a copy: protobuf bytes are read-only


def _stamp_s(msg: Any) -> float:
    """Sim time of the image, in seconds. Wall time if the sensor set no stamp."""
    stamp = msg.header.stamp
    t = stamp.sec + stamp.nsec / 1e9
    return t if t > 0 else clock.monotonic()


class GazeboCamera(Camera):
    """Camera frames from a Gazebo camera sensor over gz-transport.

    The sensor publishes every frame it renders (often 30 per second or more).
    We keep one every `frame_interval_s`, measured in sim time from the image
    header so a sim running slower than real time still gives one frame per
    interval of flight. Frames get consecutive numbers from 0.

    gz-transport calls back on its own thread; frames cross to the asyncio loop
    with `call_soon_threadsafe`. The bindings (`gz.transport13`, `gz.msgs10`)
    come from the system packages, so they are imported on first use.
    """

    def __init__(
        self,
        topic: str,
        frame_interval_s: float = 0.5,
        node_factory: Callable[[], Any] | None = None,
        image_type: Any = None,
    ):
        self._topic = topic
        self._interval = frame_interval_s
        self._node_factory = node_factory
        self._image_type = image_type

    def _open(self) -> tuple[Any, Any]:
        if self._node_factory is not None:
            return self._node_factory(), self._image_type
        try:
            from gz.msgs10.image_pb2 import Image
            from gz.transport13 import Node
        except ImportError as e:
            raise RuntimeError(
                "the gazebo bindings are missing: install python3-gz-transport13 and "
                "python3-gz-msgs10 (Ubuntu 24.04, from the packages.osrfoundation.org "
                "repository) and make them visible to this Python"
            ) from e
        return Node(), Image

    async def frames(self):
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=_QUEUE_FRAMES)
        node, image_type = self._open()

        def put(msg: Any) -> None:  # runs on the loop
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(msg)

        next_at: list[float | None] = [None]  # time of the next frame to keep

        def on_image(msg: Any) -> None:  # runs on gz-transport's thread
            t = _stamp_s(msg)
            if next_at[0] is not None and t < next_at[0]:
                return
            next_at[0] = t + self._interval
            try:
                loop.call_soon_threadsafe(put, msg)
            except RuntimeError:
                pass  # the loop closed while the sim was still publishing

        if not node.subscribe(image_type, self._topic, on_image):
            raise RuntimeError(f"could not subscribe to gazebo topic {self._topic}")

        seq = 0
        try:
            while True:
                msg = await queue.get()
                captured_at = clock.now()
                image = await loop.run_in_executor(None, decode_image, msg)
                yield Frame(seq=seq, captured_at=captured_at, image=image)
                seq += 1
        finally:
            node.unsubscribe(self._topic)
