from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch

from app.utils.classes import NUM_CLASSES  # noqa: F401  (re-exported for the inference modules)

MODEL_SIZE = 640  # the model works on 640 x 640 images; depth and normals come back at this size


@dataclass(frozen=True)
class InferenceResult:
    """What the model returns for one frame.

    Depth and normals are MODEL_SIZE x MODEL_SIZE. `seg` is 80 x 80 (the
    segmentation head is 8x coarser than the input); the packager enlarges it.
    """

    seg: torch.Tensor      # (80, 80) uint8, class id 0..NUM_CLASSES-1
    depth: torch.Tensor    # (MODEL_SIZE, MODEL_SIZE) float32, metres
    normals: torch.Tensor  # (MODEL_SIZE, MODEL_SIZE, 3) float32, unit-length vectors


class Inference(ABC):
    @abstractmethod
    def infer(self, image: torch.Tensor) -> InferenceResult:
        """Run the model on one RGB uint8 image of shape (H, W, 3).

        Blocking: call it through an executor, not directly from the event loop.
        """
