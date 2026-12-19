from dataclasses import dataclass
from datetime import datetime
import numpy as np


@dataclass(frozen=True)
class Frame:
    seq: int
    captured_at: datetime
    image: np.ndarray