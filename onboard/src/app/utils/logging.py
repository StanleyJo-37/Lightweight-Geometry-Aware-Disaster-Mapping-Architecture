import atexit
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

from app.utils import clock


class MissionLogger:
    """Writes one JSON object per line (JSONL) describing what happened in a mission run."""

    def __init__(self, path: Path, console: bool = False):
        self._path = Path(path)
        self._console = console
        self._file = None

    def open(self) -> "MissionLogger":
        """Create the folder and open the log file. Returns self for chaining.

        Also registers close() to run when the program exits.
        """
        if self._file is None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(self._path, "a", buffering=1)
            atexit.register(self.close)
        return self

    def _write(self, event: str, **fields) -> None:
        """Write one event as one line. Event methods call this."""
        if self._file is None:
            warnings.warn(
                "MissionLogger was not opened: opening it now. Call open() first.",
                RuntimeWarning,
                stacklevel=3,  # point at the code that logged the event
            )
        else:
            record = {"ts": clock.to_iso(clock.now()), "event": event, **fields}
            self._file.write(json.dumps(record) + "\n")
            if self._console:
                print(self._format_console(record), file=sys.stderr, flush=True)

    @staticmethod
    def _format_console(record: dict, max_len: int = 80) -> str:
        """One short human-readable line: `10:00:17.500 ack seq=3 quality=high ...`.

        The file keeps the full record. Long values (like the whole config in
        mission_start) are cut here so the console stays readable.
        """
        fields = []
        for key, value in record.items():
            if key in ("ts", "event"):
                continue
            text = value if isinstance(value, str) else json.dumps(value)
            if len(text) > max_len:
                text = text[: max_len - 1] + "…"
            fields.append(f"{key}={text}")
        time_of_day = record["ts"][11:-1]  # "2026-12-20T10:00:17.500Z" -> "10:00:17.500"
        return f"{time_of_day} {record['event']} " + " ".join(fields)

    def close(self) -> None:
        """Close the log file. Safe to call more than once, or before open()."""
        atexit.unregister(self.close)
        if self._file is not None:
            self._file.close()

    def frame_captured(self, seq: int, captured_at: datetime) -> None:
        self._write("frame_captured", seq=seq, captured_at=clock.to_iso(captured_at))

    def mission_start(
        self, config_hash: str, config: dict, mission_id: str | None = None, run: dict | None = None
    ) -> None:
        """`mission_id` is the folder name on the ground station; `run` is the
        experiment cell (setup, fault, seed). Both let the logs of the 60 runs
        be told apart without parsing the config."""
        self._write(
            "mission_start", config_hash=config_hash, mission_id=mission_id, run=run, config=config
        )

    def mission_end(
        self, frames_captured: int | None, duration_s: float, reason: str = "completed"
    ) -> None:
        """`reason`: completed, signal (graceful stop), drain_timeout (ended with
        packages still queued) or aborted (cut short).
        `frames_captured` is None when it is not known (aborted)."""
        self._write(
            "mission_end",
            frames_captured=frames_captured,
            duration_s=round(duration_s, 3),
            reason=reason,
        )

    def telemetry_failed(self, reason: str) -> None:
        """The position source stopped. The mission goes on; frames carry no position."""
        self._write("telemetry_failed", reason=reason)

    def inference_done(self, seq: int, ms: float) -> None:
        self._write("inference_done", seq=seq, ms=round(ms, 2))

    def packaged(
        self, seq: int, ms: float, bytes_per_level: dict[str, int], damage_score: float
    ) -> None:
        self._write(
            "packaged", seq=seq, ms=round(ms, 2), bytes=bytes_per_level, damage_score=damage_score
        )

    def queued(self, seq: int, quality: str, kind: str, bytes: int) -> None:
        """A package is safely on disk, waiting to be sent (store-and-forward only)."""
        self._write("queued", seq=seq, quality=quality, kind=kind, bytes=bytes)

    def queue_stats(self, frames: int, bytes: int) -> None:
        """Snapshot of the disk queue (store-and-forward only), logged periodically."""
        self._write("queue_stats", frames=frames, bytes=bytes)

    def frame_lost(self, seq: int, quality: str, kind: str, bytes: int, reason: str) -> None:
        """A package was dropped for good (direct sender: no queue, no retry)."""
        self._write(
            "frame_lost", seq=seq, quality=quality, kind=kind, bytes=bytes, reason=reason
        )

    def level_change(
        self, old: str, new: str, reason: str,
        estimate_bps: float | None, oldest_wait_s: float | None,
    ) -> None:
        """The quality policy moved the level. `reason`: no_fit (the level does
        not fit the measured speed), wait_2s (a new frame waited too long) or
        fits_up (the next level up fits). `estimate_bps` is the speed estimate
        at that moment (None before the first measurement)."""
        self._write(
            "level_change", old=old, new=new, reason=reason,
            estimate_bps=None if estimate_bps is None else round(estimate_bps),
            oldest_wait_s=None if oldest_wait_s is None else round(oldest_wait_s, 3),
        )

    def frame_started(
        self, seq: int, queued_at: str, started_at: str, wait_s: float, level: str
    ) -> None:
        """A new frame starts its first send, at `level`, after waiting `wait_s`."""
        self._write(
            "frame_started", seq=seq, queued_at=queued_at, started_at=started_at,
            wait_s=round(wait_s, 3), level=level,
        )

    def upload_start(self, seq: int, quality: str, kind: str, bytes: int) -> None:
        self._write("upload_start", seq=seq, quality=quality, kind=kind, bytes=bytes)

    def upload_resumed(
        self, seq: int, quality: str, kind: str, bytes: int, offset: int
    ) -> None:
        """An upload that was paused, interrupted or failed continues from `offset`."""
        self._write(
            "upload_resumed", seq=seq, quality=quality, kind=kind, bytes=bytes, offset=offset
        )

    def upload_paused(
        self, seq: int, quality: str, kind: str, bytes: int, offset: int
    ) -> None:
        """An upgrade made way for a new frame. It keeps `offset`."""
        self._write(
            "upload_paused", seq=seq, quality=quality, kind=kind, bytes=bytes, offset=offset
        )

    def upload_interrupted(
        self, seq: int, quality: str, kind: str, bytes: int, offset: int, kept: bool
    ) -> None:
        """A new frame's send was stopped by a step down. `kept`: the partial
        upload stays for later (high), otherwise it was discarded."""
        self._write(
            "upload_interrupted", seq=seq, quality=quality, kind=kind, bytes=bytes,
            offset=offset, kept=kept,
        )

    def upload_complete(
        self, seq: int, quality: str, kind: str, bytes: int, active_s: float
    ) -> None:
        """`active_s` counts only time spent sending, not paused time."""
        self._write(
            "upload_complete", seq=seq, quality=quality, kind=kind, bytes=bytes,
            active_s=round(active_s, 3),
            speed_bps=round(bytes * 8 / active_s) if active_s > 0 else None,
        )

    def transport(self, protocol: str, subflows: int | None, fallback: bool) -> None:
        """The uplink connection changed: `protocol` is mptcp or tcp, `subflows` the
        number of MPTCP paths in use, `fallback` an MPTCP socket forced down to one
        plain TCP path by the peer."""
        self._write("transport", protocol=protocol, subflows=subflows, fallback=fallback)

    def drain_timeout(self, remaining: int) -> None:
        """The end-of-mission wait ran out with packages still queued on disk."""
        self._write("drain_timeout", remaining=remaining)

    def send_attempt(self, seq: int, quality: str, kind: str, bytes: int) -> None:
        self._write("send_attempt", seq=seq, quality=quality, kind=kind, bytes=bytes)

    def ack(self, seq: int, quality: str, kind: str, bytes: int, latency_ms: float) -> None:
        self._write(
            "ack", seq=seq, quality=quality, kind=kind, bytes=bytes,
            latency_ms=round(latency_ms, 2),
        )

    def send_failed(
        self, seq: int, quality: str, kind: str, bytes: int, latency_ms: float, reason: str
    ) -> None:
        self._write(
            "send_failed", seq=seq, quality=quality, kind=kind, bytes=bytes,
            latency_ms=round(latency_ms, 2), reason=reason,
        )
