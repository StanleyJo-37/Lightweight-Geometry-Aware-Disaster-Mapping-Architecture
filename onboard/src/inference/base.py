from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from utils.classes import NUM_CLASSES  # noqa: F401  (re-exported for the inference modules)


MODEL_SIZE = 640  # the model works on (and returns) 640 x 640 maps


@dataclass(frozen=True)
class InferenceResult:
    """What the model returns for one frame. All maps are MODEL_SIZE x MODEL_SIZE."""

    seg: np.ndarray      # (H, W) uint8, class id 0..NUM_CLASSES-1
    depth: np.ndarray    # (H, W) float32, metres
    normals: np.ndarray  # (H, W, 3) float32, unit-length vectors


class Inference(ABC):
    @abstractmethod
    def infer(self, image: np.ndarray) -> InferenceResult:
        """Run the model on one RGB uint8 image of shape (H, W, 3).

        Blocking: call it through an executor, not directly from the event loop.
        """
