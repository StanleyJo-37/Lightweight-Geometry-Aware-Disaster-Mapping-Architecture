from datetime import datetime
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Frame:
    seq: int
    captured_at: datetime
    image: torch.Tensor