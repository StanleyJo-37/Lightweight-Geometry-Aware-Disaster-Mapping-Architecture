"""Write a small fake recording that ReplayCamera can play.

Usage (from onboard/):
    uv run python scripts/make_dummy_recording.py [out_dir] [n_frames]

Layout written (see the recording format in docs/drone-app-plan.md):
    out_dir/manifest.json
    out_dir/index.jsonl          one JSON object per frame
    out_dir/frames/000000.png    640x640 RGB
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 640
FPS = 2.0


def make_frame(seq: int, rng: np.random.Generator) -> np.ndarray:
    """A synthetic aerial-looking image: a gradient with coloured blocks.

    Smooth shapes compress well, so the PNGs stay small (random noise would not).
    """
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    img = np.stack(
        [(x * 255 // SIZE), (y * 255 // SIZE), np.full((SIZE, SIZE), (seq * 40) % 256)],
        axis=-1,
    ).astype(np.uint8)
    for _ in range(8):  # blocks stand in for buildings, roads, water
        x0, y0 = rng.integers(0, SIZE - 120, 2)
        w, h = rng.integers(40, 120, 2)
        img[y0 : y0 + h, x0 : x0 + w] = rng.integers(0, 256, 3, dtype=np.uint8)
    return img


def make_recording(out_dir: Path, n_frames: int = 10, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)

    with open(out_dir / "index.jsonl", "w") as index:
        for seq in range(n_frames):
            name = f"frames/{seq:06d}.png"
            Image.fromarray(make_frame(seq, rng)).save(out_dir / name)
            entry = {
                "seq": seq,
                "offset_s": seq / FPS,
                "file": name,
                "position": {  # straight line heading east at 60 m
                    "lat": 0.0,
                    "lon": round(seq * 0.00001, 6),
                    "alt_m": 60.0,
                    "heading_deg": 90.0,
                },
            }
            index.write(json.dumps(entry) + "\n")

    manifest = {"fps": FPS, "width": SIZE, "height": SIZE, "frames": n_frames,
                "seed": seed, "note": "dummy recording, not a real flight"}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("recordings/dummy")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    make_recording(out, n)
    print(f"wrote {n} frames to {out}")
