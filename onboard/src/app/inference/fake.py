import zlib

import numpy as np
import torch

from app.inference.base import MODEL_SIZE, NUM_CLASSES, Inference, InferenceResult

SEG_SIZE = 80  # the real segmentation head returns 80 x 80
GRID = 16  # the fake segmentation is a GRID x GRID mosaic of class ids

# Rough share of each class (0 background ... 10 pool). Damage classes
# (3, 4, 5, 7) are rarer, but every class shows up across frames.
CLASS_WEIGHTS = np.array([30, 8, 14, 6, 5, 3, 12, 4, 3, 12, 3], dtype=float)
CLASS_WEIGHTS /= CLASS_WEIGHTS.sum()


class FakeInference(Inference):
    """Dummy model: deterministic made-up maps, no real model needed.

    The same image (and seed) always gives the same result.
    """

    def __init__(self, seed: int = 0):
        self._seed = seed

    def infer(self, image: torch.Tensor) -> InferenceResult:
        rng = np.random.default_rng([self._seed, zlib.crc32(image.cpu().numpy().tobytes())])
        n = MODEL_SIZE

        # Segmentation: random class ids on a coarse grid, blown up to SEG_SIZE x SEG_SIZE.
        cells = rng.choice(NUM_CLASSES, size=(GRID, GRID), p=CLASS_WEIGHTS)
        seg = np.kron(cells, np.ones((SEG_SIZE // GRID, SEG_SIZE // GRID))).astype(np.uint8)

        # Depth: about 60 m, sloping across the frame, plus a little noise.
        slope = np.linspace(-3.0, 3.0, n)[None, :]
        depth = (60.0 + slope + rng.normal(0.0, 0.3, (n, n))).astype(np.float32)

        # Normals: mostly pointing up (0, 0, 1) with small random tilts.
        tilt = rng.normal(0.0, 0.1, (n, n, 2))
        normals = np.concatenate([tilt, np.ones((n, n, 1))], axis=-1)
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)

        return InferenceResult(
            seg=torch.from_numpy(seg), 
            depth=torch.from_numpy(depth), 
            normals=torch.from_numpy(normals.astype(np.float32))
        )
