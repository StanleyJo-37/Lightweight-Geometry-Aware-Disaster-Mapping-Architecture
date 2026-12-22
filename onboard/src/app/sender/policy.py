from dataclasses import dataclass

from app.config import AdaptiveQualityConfig
from app.packager.package import Quality


@dataclass(frozen=True)
class LevelChange:
    old: Quality
    new: Quality
    reason: str
    queue_len: int
    held_s: float

LEVELS = [Quality.HIGH, Quality.MEDIUM, Quality.LOW]

class QualityPolicy:
    def __init__(self, cfg: AdaptiveQualityConfig):
        self._cfg = cfg
        self.level = Quality.HIGH
        self._backlog_since: float | None = None
        self._empty_since: float | None = None

    def tick(self, queue_len: int, now: float) -> LevelChange | None:
        if queue_len >= self._cfg.backlog_frames_high:
            if self._backlog_since is None:
                self._backlog_since = now
        else:
            self._backlog_since = None

        if queue_len == 0:
            if self._empty_since is None:
                self._empty_since = now
        else:
            self._empty_since = None

        if self._backlog_since is not None:
            held = now - self._backlog_since
            if held >= self._cfg.step_down_after_s:
                return self._step(+1, "backlog", queue_len, held)

        if self._empty_since is not None:
            held = now - self._empty_since
            if held >= self._cfg.step_up_after_s:
                return self._step(-1, "empty", queue_len, held)

        return None

    def _step(
        self, direction: int, reason: str, queue_len: int, held_s: float
    ) -> LevelChange | None:
        i = LEVELS.index(self.level) + direction
        if not 0 <= i < len(LEVELS):
            return None

        old, self.level = self.level, LEVELS[i]

        self._backlog_since = None
        self._empty_since = None

        return LevelChange(old, self.level, reason, queue_len, held_s)
