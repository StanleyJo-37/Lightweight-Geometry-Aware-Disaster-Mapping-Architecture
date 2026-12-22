"""Where packages live on disk, and the arrival log.

    <data_dir>/<mission_id>/<frame_seq>_<quality>/   the PNGs and meta.json
    <data_dir>/<mission_id>/arrivals.jsonl           one line per package that arrived
"""

import asyncio
import json
import shutil
from pathlib import Path

from .models import QUALITY_ORDER, Meta


class Locks:
    """The app's locks. One per frame, so requests for the same frame are
    handled one at a time (spec §3) while other frames, and the same frame
    number in another mission, go on concurrently. One per chunked upload,
    so check-offset-then-append never interleaves."""

    def __init__(self) -> None:
        self._frames: dict[tuple[str, int], asyncio.Lock] = {}
        self._uploads: dict[str, asyncio.Lock] = {}

    def frame(self, mission_id: str, seq: int) -> asyncio.Lock:
        return self._frames.setdefault((mission_id, seq), asyncio.Lock())

    def upload(self, upload_id: str) -> asyncio.Lock:
        return self._uploads.setdefault(upload_id, asyncio.Lock())


class PackageStore:
    def __init__(self, data_dir: Path, locks: Locks) -> None:
        self.data_dir = data_dir
        self._locks = locks

    def _versions(self, mission_id: str, seq: int) -> list[Path]:
        # Folders are <frame_seq>_<quality>; a frame normally has just one.
        return list((self.data_dir / mission_id).glob(f"{seq}_*"))

    def stored_quality(self, mission_id: str, seq: int) -> str | None:
        """The best quality stored for this frame, or None."""
        qualities = [p.name.split("_")[-1] for p in self._versions(mission_id, seq)]
        return max(qualities, key=lambda q: QUALITY_ORDER.get(q, 0), default=None)

    def covered_by(self, mission_id: str, seq: int, quality: str) -> str | None:
        """If the frame is already stored at this quality or better, the arrival
        event for a package that needs no storing: duplicate or ignored."""
        stored = self.stored_quality(mission_id, seq)
        if stored is None or QUALITY_ORDER.get(stored, 0) < QUALITY_ORDER[quality]:
            return None
        return "duplicate" if stored == quality else "ignored"

    async def store(
        self, m: Meta, meta: str, files: dict[str, bytes], arrived_at: str
    ) -> str:
        """Store one package unless the frame already has this quality or better.
        Returns the arrival event: stored, upgraded, duplicate or ignored."""
        async with self._locks.frame(m.mission_id, m.frame_seq):
            mission_dir = self.data_dir / m.mission_id
            mission_dir.mkdir(parents=True, exist_ok=True)

            existing = self._versions(m.mission_id, m.frame_seq)
            event = self.covered_by(m.mission_id, m.frame_seq, m.quality)  # None: store it
            size = 0
            if event is None:
                event = "upgraded" if existing else "stored"
                # Write to a temp folder, then rename, so a crash never leaves a
                # half-written package that would later be mistaken for a stored one.
                final = mission_dir / f"{m.frame_seq}_{m.quality}"
                tmp = mission_dir / f".tmp_{m.frame_seq}_{m.quality}"
                shutil.rmtree(tmp, ignore_errors=True)
                tmp.mkdir(parents=True)
                for name, data in files.items():
                    size += len(data)
                    (tmp / f"{name}.png").write_bytes(data)
                (tmp / "meta.json").write_text(json.dumps(json.loads(meta), indent=2))
                for old in existing:  # the worse version is replaced
                    shutil.rmtree(old)
                tmp.rename(final)

            self.log_arrival(m, event, size, arrived_at)
        return event

    def log_arrival(self, m: Meta, event: str, size: int, arrived_at: str) -> None:
        """Arrival log, to cross-check against the drone's logs. Overwriting a
        package removes the earlier version, so this is the only record of it."""
        mission_dir = self.data_dir / m.mission_id
        mission_dir.mkdir(parents=True, exist_ok=True)
        with (mission_dir / "arrivals.jsonl").open("a") as log:
            log.write(json.dumps({
                "arrived_at": arrived_at, "event": event, "frame_seq": m.frame_seq,
                "quality": m.quality, "kind": m.kind, "bytes": size,
                "captured_at": m.captured_at, "sent_at": m.sent_at,
            }) + "\n")
