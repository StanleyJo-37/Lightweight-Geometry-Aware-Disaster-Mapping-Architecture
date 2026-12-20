import atexit
import json
import warnings
from datetime import datetime
from pathlib import Path

from utils import clock


class MissionLogger:
    """Writes one JSON object per line (JSONL) describing what happened in a mission run."""

    def __init__(self, path: Path):
        self._path = Path(path)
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

    def close(self) -> None:
        """Close the log file. Safe to call more than once, or before open()."""
        atexit.unregister(self.close)
        if self._file is not None:
            self._file.close()

    def frame_captured(self, seq: int, captured_at: datetime) -> None:
        self._write("frame_captured", seq=seq, captured_at=clock.to_iso(captured_at))

    def mission_start(self, config_hash: str, config: dict) -> None:
        self._write("mission_start", config_hash=config_hash, config=config)

    def mission_end(self, frames_captured: int, duration_s: float) -> None:
        self._write(
            "mission_end",
            frames_captured=frames_captured,
            duration_s=round(duration_s, 3),
        )

    def inference_done(self, seq: int, ms: float) -> None:
        self._write("inference_done", seq=seq, ms=round(ms, 2))

    def packaged(self, seq: int, ms: float, bytes_per_level: dict[str, int]) -> None:
        self._write("packaged", seq=seq, ms=round(ms, 2), bytes=bytes_per_level)
