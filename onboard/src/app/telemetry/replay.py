import json
from pathlib import Path

from app.camera.types import Frame
from app.telemetry.base import Position, Telemetry


class ReplayTelemetry(Telemetry):
    """The positions saved with a recorded flight, looked up by frame number,
    so every replay tags the same frames with the same positions.

    Reads `position` from each line of `recording_dir/index.jsonl`.
    """

    def __init__(self, recording_dir: Path):
        self._positions: dict[int, Position] = {}
        with open(Path(recording_dir) / "index.jsonl") as f:
            for line in f:
                if not line.strip():
                    continue
                entry = json.loads(line)
                if p := entry.get("position"):
                    self._positions[entry["seq"]] = Position(
                        p["lat"], p["lon"], p["alt_m"], p.get("heading_deg")
                    )

    def position_for(self, frame: Frame) -> Position | None:
        return self._positions.get(frame.seq)
