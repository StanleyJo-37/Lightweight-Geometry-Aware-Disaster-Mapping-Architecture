"""Where the drone is. Each frame is tagged with the position nearest its capture time."""

from abc import ABC, abstractmethod
from bisect import bisect_left
from dataclasses import asdict, dataclass
from datetime import datetime

from app.camera.types import Frame


@dataclass(frozen=True)
class Position:
    lat: float
    lon: float
    alt_m: float
    heading_deg: float | None  # None until the first heading arrives

    def to_dict(self) -> dict:
        return asdict(self)


class Telemetry(ABC):
    @abstractmethod
    def position_for(self, frame: Frame) -> Position | None:
        """The position to tag `frame` with, or None when there is no usable one."""

    async def run(self) -> None:
        """Background work (e.g. reading a MAVLink stream). Runs until cancelled.
        Sources that need none can leave this as it is."""


class NoTelemetry(Telemetry):
    """Frames carry no position."""

    def position_for(self, frame: Frame) -> Position | None:
        return None


class PositionBuffer:
    """A short history of timestamped positions, oldest dropped first."""

    def __init__(self, keep_s: float = 30.0):
        self._keep_s = keep_s
        self._items: list[tuple[datetime, Position]] = []  # oldest first

    def add(self, at: datetime, position: Position) -> None:
        self._items.append((at, position))
        while (at - self._items[0][0]).total_seconds() > self._keep_s:
            self._items.pop(0)

    def latest(self) -> Position | None:
        return self._items[-1][1] if self._items else None

    def at(self, t: datetime, max_age_s: float) -> Position | None:
        """The sample closest in time to `t`, or None if even that one is
        more than `max_age_s` away (a stale position is worse than none)."""
        if not self._items:
            return None
        times = [item[0] for item in self._items]
        i = bisect_left(times, t)
        candidates = self._items[i - 1 : i + 1] if i > 0 else self._items[:1]
        when, position = min(candidates, key=lambda item: abs((item[0] - t).total_seconds()))
        return position if abs((when - t).total_seconds()) <= max_age_s else None
