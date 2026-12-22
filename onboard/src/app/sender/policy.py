"""Which quality level new frames are sent at (rate based, after FESTIVE).

Jiang, Sekar, Zhang: "Improving Fairness, Efficiency, and Stability in
HTTP-based Adaptive Video Streaming with FESTIVE", CoNEXT 2012. Adapted:
harmonic mean of recent speeds, a 0.85 margin, step down at once, step up
gradually one level at a time.

Pure logic: no clock and no I/O. The caller passes `now` and the wait of the
oldest waiting frame, so the same inputs always give the same decisions.
"""

from collections import deque
from dataclasses import dataclass

from app.config import AdaptiveQualityConfig
from app.packager.package import Quality

LEVELS = [Quality.HIGH, Quality.MEDIUM, Quality.LOW]


@dataclass(frozen=True)
class LevelChange:
    old: Quality
    new: Quality
    reason: str  # no_fit, wait_2s or fits_up
    estimate_bps: float | None
    oldest_wait_s: float | None


def harmonic_mean(values) -> float:
    return len(values) / sum(1 / v for v in values)


class QualityPolicy:
    def __init__(self, cfg: AdaptiveQualityConfig):
        self._cfg = cfg
        self.level = Quality(cfg.start_level)
        self._speeds: deque[float] = deque(maxlen=cfg.speed_window)  # bytes/s
        self._sizes = {q: deque(maxlen=cfg.size_window) for q in Quality}
        self._frames_at_level = 0
        self._changed_at: float | None = None

    # --- measurements -------------------------------------------------

    def record_sizes(self, sizes: dict[Quality, int]) -> None:
        """Package sizes of one new frame, all three levels (from the packager,
        so every level has a size from the first frame on)."""
        for quality, size in sizes.items():
            self._sizes[quality].append(size)

    def record_send(self, quality: Quality, nbytes: int, active_s: float) -> None:
        """A package was acked after `active_s` seconds of actual sending
        (pauses excluded). Low packages are too small to measure throughput
        (latency dominates), so they are skipped."""
        if quality is Quality.LOW or active_s <= 0:
            return
        self._speeds.append(nbytes / active_s)

    def note_frame_sent(self, quality: Quality) -> None:
        """A new frame was fully sent at `quality` (counts for stepping up)."""
        if quality is self.level:
            self._frames_at_level += 1

    @property
    def estimate(self) -> float | None:
        """Bytes per second, or None before the first measurement."""
        return harmonic_mean(self._speeds) if self._speeds else None

    def avg_size(self, level: Quality) -> float | None:
        sizes = self._sizes[level]
        return sum(sizes) / len(sizes) if sizes else None

    def fits(self, level: Quality) -> bool:
        """Can a frame at `level` be sent within one frame interval?
        True while there is nothing to judge by (so the first frame goes at high)."""
        estimate, size = self.estimate, self.avg_size(level)
        if estimate is None or size is None:
            return True
        return size / (self._cfg.margin * estimate) < self._cfg.frame_interval_s

    # --- decisions ----------------------------------------------------

    def evaluate(self, now: float, oldest_wait_s: float | None) -> LevelChange | None:
        """Call after every event and on a periodic tick. `oldest_wait_s` is
        how long the oldest waiting new frame has waited (None if none waits)."""
        i = LEVELS.index(self.level)
        can_down, can_up = i < len(LEVELS) - 1, i > 0

        if can_down and not self.fits(self.level):
            return self._step(+1, "no_fit", now, oldest_wait_s)
        # Backup for outages and a slow first frame, when no send completes and
        # so no speed is measured. Needs a full wait since the last change, so
        # one long wait does not push the level down twice in a row.
        if (
            can_down
            and oldest_wait_s is not None
            and oldest_wait_s >= self._cfg.step_down_wait_s
            and (self._changed_at is None or now - self._changed_at >= self._cfg.step_down_wait_s)
        ):
            return self._step(+1, "wait_2s", now, oldest_wait_s)
        # Stepping up needs a measurement: without one fits() is always True.
        if (
            can_up
            and self.estimate is not None
            and self._frames_at_level >= self._cfg.step_up_min_frames
            and self.fits(LEVELS[i - 1])
        ):
            return self._step(-1, "fits_up", now, oldest_wait_s)
        return None

    def _step(
        self, direction: int, reason: str, now: float, oldest_wait_s: float | None
    ) -> LevelChange:
        old = self.level
        self.level = LEVELS[LEVELS.index(old) + direction]
        self._frames_at_level = 0
        self._changed_at = now
        estimate = self.estimate
        return LevelChange(
            old, self.level, reason,
            None if estimate is None else estimate * 8, oldest_wait_s,
        )
