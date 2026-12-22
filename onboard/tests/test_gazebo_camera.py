import asyncio
import contextlib
import threading
from types import SimpleNamespace

import pytest
import torch

from app.camera.gazebo import GazeboCamera, decode_image
from app.config import CameraConfig
from app.main import build_camera


def image(t: float, fmt=3, w=4, h=2, pad=0, fill=None):
    """A stand-in for gz.msgs.Image."""
    ch = 4 if fmt in (4, 5) else 3
    row = bytes(fill if fill is not None else [10, 20, 30, 255][:ch]) * w + bytes(pad)
    return SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=int(t), nsec=int((t % 1) * 1e9))),
        width=w, height=h, step=len(row), data=row * h, pixel_format_type=fmt,
    )


class FakeNode:
    def __init__(self, ok=True):
        self.ok = ok
        self.callback = None
        self.topic = None
        self.unsubscribed = []

    def subscribe(self, msg_type, topic, callback):
        self.topic, self.callback = topic, callback
        return self.ok

    def unsubscribe(self, topic):
        self.unsubscribed.append(topic)

    def publish_from_thread(self, msgs):
        t = threading.Thread(target=lambda: [self.callback(m) for m in msgs])
        t.start()
        t.join()


async def take(cam, n):
    out = []
    async with contextlib.aclosing(cam.frames()) as frames:
        async for f in frames:
            out.append(f)
            if len(out) == n:
                break
    return out


async def test_keeps_one_frame_per_interval_of_sim_time():
    node = FakeNode()
    cam = GazeboCamera("/cam", 0.5, node_factory=lambda: node, image_type=object)
    task = asyncio.create_task(take(cam, 3))
    while node.callback is None:
        await asyncio.sleep(0)
    # 30 fps for two seconds
    node.publish_from_thread([image((i + 1) / 30) for i in range(60)])
    frames = await asyncio.wait_for(task, 2)
    assert [f.seq for f in frames] == [0, 1, 2]
    assert all(f.image.shape == (2, 4, 3) and f.image.dtype == torch.uint8 for f in frames)
    assert node.unsubscribed == ["/cam"]


async def test_frames_without_a_stamp_are_still_thinned_by_wall_time():
    node = FakeNode()
    cam = GazeboCamera("/cam", 60.0, node_factory=lambda: node, image_type=object)
    task = asyncio.create_task(take(cam, 1))
    while node.callback is None:
        await asyncio.sleep(0)
    node.publish_from_thread([image(0.0) for _ in range(10)])
    frames = await asyncio.wait_for(task, 2)
    assert len(frames) == 1


async def test_subscribe_failure_is_an_error():
    cam = GazeboCamera("/cam", node_factory=lambda: FakeNode(ok=False), image_type=object)
    with pytest.raises(RuntimeError, match="/cam"):
        await take(cam, 1)


async def test_missing_bindings_say_how_to_install(monkeypatch):
    import builtins
    real = builtins.__import__

    def fake(name, *a, **k):
        if name.startswith("gz."):
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(RuntimeError, match="python3-gz-transport13"):
        await take(GazeboCamera("/cam"), 1)


def test_decode_rgb_and_bgr():
    rgb = decode_image(image(0, fmt=3, fill=[1, 2, 3]))
    assert rgb[0, 0].tolist() == [1, 2, 3]
    bgr = decode_image(image(0, fmt=8, fill=[1, 2, 3]))
    assert bgr[0, 0].tolist() == [3, 2, 1]
    bgra = decode_image(image(0, fmt=5, fill=[1, 2, 3, 255]))
    assert bgra.shape == (2, 4, 3) and bgra[0, 0].tolist() == [3, 2, 1]


def test_decode_ignores_row_padding():
    img = decode_image(image(0, fmt=3, w=4, h=2, pad=5, fill=[7, 8, 9]))
    assert img.shape == (2, 4, 3)
    assert (img == torch.tensor([7, 8, 9], dtype=torch.uint8)).all()


def test_decode_rejects_other_formats():
    with pytest.raises(ValueError, match="pixel format"):
        decode_image(image(0, fmt=13))


def test_build_camera_gazebo():
    cam = build_camera(CameraConfig(backend="gazebo", gazebo_topic="/x", fps=4.0))
    assert isinstance(cam, GazeboCamera)
    assert cam._topic == "/x" and cam._interval == 0.25
