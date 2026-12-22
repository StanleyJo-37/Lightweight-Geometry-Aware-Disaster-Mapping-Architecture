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

    def mission_start(self, config_hash: str, config: dict) -> None:
        self._write("mission_start", config_hash=config_hash, config=config)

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

    def inference_done(self, seq: int, ms: float) -> None:
        self._write("inference_done", seq=seq, ms=round(ms, 2))

    def packaged(self, seq: int, ms: float, bytes_per_level: dict[str, int]) -> None:
        self._write("packaged", seq=seq, ms=round(ms, 2), bytes=bytes_per_level)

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
        self, old: str, new: str, reason: str, quick_len: int, held_s: float
    ) -> None:
        """The quality policy moved the level. `reason`: backlog (link too slow)
        or empty (link has room), which had held for `held_s` seconds."""
        self._write(
            "level_change", old=old, new=new, reason=reason,
            quick_len=quick_len, held_s=round(held_s, 3),
        )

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
