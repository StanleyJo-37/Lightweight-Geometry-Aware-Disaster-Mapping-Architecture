import asyncio
import json
from pathlib import Path

import torch
import numpy as np
from PIL import Image

from onboard.src.onboard.camera.base import Camera
from onboard.src.onboard.camera.types import Frame
from onboard.src.onboard.utils import clock


class ReplayCamera(Camera):
    """Plays back a recorded flight: frames come out at their original timing.

    Expects `recording_dir/index.jsonl`, one JSON object per line with at least
    `seq`, `offset_s` (seconds since the start of the recording) and `file`
    (image path relative to `recording_dir`).
    """

    def __init__(self, recording_dir: Path, speed: float = 1.0):
        self._dir = Path(recording_dir)
        self._speed = speed
        with open(self._dir / "index.jsonl") as f:
            self._entries = [json.loads(line) for line in f if line.strip()]

    async def frames(self):
        start = clock.monotonic()
        for e in self._entries:
            wait = start + e["offset_s"] / self._speed - clock.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            image = np.asarray(Image.open(self._dir / e["file"]).convert("RGB"))
            image = torch.from_numpy(image)
            yield Frame(seq=e["seq"], captured_at=clock.now(), image=image)
