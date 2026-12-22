from datetime import datetime
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Frame:
    seq: int
    captured_at: datetime
    image: torch.Tensor
    position: dict | None = None  # lat, lon, alt_m, heading_deg; set by the telemetry stage