from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch

from onboard.src.onboard.utils.classes import NUM_CLASSES  # noqa: F401  (re-exported for the inference modules)


MODEL_SIZE = 640  # the model works on (and returns) 640 x 640 maps


@dataclass(frozen=True)
class InferenceResult:
    """What the model returns for one frame. All maps are MODEL_SIZE x MODEL_SIZE."""

    seg: torch.Tensor      # (H, W) uint8, class id 0..NUM_CLASSES-1
    depth: torch.Tensor    # (H, W) float32, metres
    normals: torch.Tensor  # (H, W, 3) float32, unit-length vectors


class Inference(ABC):
    @abstractmethod
    def infer(self, image: torch.Tensor) -> InferenceResult:
        """Run the model on one RGB uint8 image of shape (H, W, 3).

        Blocking: call it through an executor, not directly from the event loop.
        """
