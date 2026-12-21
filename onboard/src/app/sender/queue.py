import json
import os
import shutil
import sqlite3
from dataclasses import dataclass
from pathlib import Path
import threading

from app.packager.package import Package, Quality
from app.utils import clock

@dataclass(frozen=True)
class Entry:
    mission_id: str
    frame_seq: int
    quality: str
    kind: str
    damage_score: float
    bytes: int

class DiskQueue:
    def __init__(self, dir: Path):
        self._dir = Path(dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self._dir / "queue.db", check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS queue (
                mission_id   TEXT    NOT NULL,
                frame_seq    INTEGER NOT NULL,
                quality      TEXT    NOT NULL,
                kind         TEXT    NOT NULL,
                state        TEXT    NOT NULL DEFAULT 'pending',
                damage_score REAL    NOT NULL,
                captured_at  TEXT    NOT NULL,
                bytes        INTEGER NOT NULL,
                attempts     INTEGER NOT NULL DEFAULT 0,
                enqueued_at  TEXT    NOT NULL,
                PRIMARY KEY (mission_id, frame_seq, quality)
            )
        """)
        self._db.execute("UPDATE queue SET state='pending' WHERE state='inflight'")
        self._db.commit()
        self.orphans_removed = self._remove_orphans()

    def _remove_orphans(self) -> int:
        """Delete package folders that no row points to. Returns how many.

        Two crashes leave them behind: one between writing the files and
        inserting the row (a `.tmp` or finished folder with no row), and one
        between deleting the row and deleting the files in mark_acked. Rows
        are the truth: a folder with no row will never be sent.
        """
        known = {
            self.to_folder(mission_id, seq, quality)
            for mission_id, seq, quality in self._db.execute(
                "SELECT mission_id, frame_seq, quality FROM queue"
            )
        }
        removed = 0
        for mission_dir in (p for p in self._dir.iterdir() if p.is_dir()):
            for folder in (p for p in mission_dir.iterdir() if p.is_dir()):
                if folder not in known:
                    shutil.rmtree(folder, ignore_errors=True)
                    removed += 1
            if not any(mission_dir.iterdir()):
                mission_dir.rmdir()  # nothing left for this mission
        return removed

    def to_folder(self, mission_id: str, seq: int, quality: str) -> Path:
        return self._dir / mission_id / f"{seq}_{quality}"

    def put(self, package: Package, mission_id: str, kind: str) -> None:
        """Store one package: files first, row last, so a crash never leaves a
        row without its files. Putting the same package twice does nothing."""
        final = self.to_folder(mission_id, package.seq, package.quality.value)
        if final.exists():
            return

        # Write into a temp folder next to the final one, then rename it into
        # place: the rename is atomic, so `final` is never half-written.
        tmp = final.with_name(final.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)  # leftovers from an earlier crash
        tmp.mkdir(parents=True)

        files = {f"{name}.png": data for name, data in package.files.items()}
        files["meta.json"] = json.dumps(package.meta).encode()
        for filename, data in files.items():
            with open(tmp / filename, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())  # on disk, not just in the OS cache
        tmp.rename(final)

        with self._lock, self._db:
            self._db.execute(
                "INSERT OR IGNORE INTO queue (mission_id, frame_seq, quality, kind, "
                "damage_score, captured_at, bytes, enqueued_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    mission_id, package.seq, package.quality.value, kind,
                    package.meta["damage"]["score"], package.meta["captured_at"],
                    package.size, clock.to_iso(clock.now()),
                ),
            )

    def next(self) -> Entry | None:
        """The oldest package that is waiting to be sent, or None.

        Only looks: it does not mark the package as in flight (mark_inflight
        does that) and does not read its files.
        """
        with self._lock:
            row = self._db.execute(
                "SELECT mission_id, frame_seq, quality, kind, damage_score, bytes "
                "FROM queue WHERE state = 'pending' ORDER BY rowid LIMIT 1"
            ).fetchone()
        return Entry(*row) if row else None

    def load(self, entry: Entry) -> Package:
        folder = self.to_folder(entry.mission_id, entry.frame_seq, entry.quality)
        meta = json.loads((folder / "meta.json").read_text())
        files = {p.stem: p.read_bytes() for p in folder.glob("*.png")}
        return Package(
            seq=entry.frame_seq,
            quality=Quality(entry.quality),
            meta=meta,
            files=files
        )
        
    def _set_state(self, entry: Entry, state: str, attempts_delta: int = 0) -> None:
        with self._lock, self._db:
            self._db.execute(
                "UPDATE queue SET state=?, attempts=attempts+? "
                "WHERE mission_id=? AND frame_seq=? AND quality=?",
                (state, attempts_delta, entry.mission_id, entry.frame_seq, entry.quality),
            )

    def requeue(self, entry: Entry) -> None:
        """A send failed: put the package back so it is retried."""
        self._set_state(entry, "pending")

    def mark_inflight(self, entry: Entry) -> None:
        """Claim a package for sending, so next() does not return it again."""
        self._set_state(entry, "inflight", attempts_delta=1)

    def mark_acked(self, entry: Entry) -> None:
        """The ground station acked it: delete the row, then the files.

        Row first: a crash in between leaves a folder with no row (cleaned up
        at start-up), never a row whose files are gone.
        """
        with self._lock, self._db:
            self._db.execute(
                "DELETE FROM queue WHERE mission_id=? AND frame_seq=? AND quality=?",
                (entry.mission_id, entry.frame_seq, entry.quality),
            )
        shutil.rmtree(
            self.to_folder(entry.mission_id, entry.frame_seq, entry.quality),
            ignore_errors=True,
        )

    def count(self) -> int:
        """How many packages are still queued (pending or in flight)."""
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM queue").fetchone()[0]

    def stats(self) -> tuple[int, int]:
        """(packages, bytes) still queued, pending or in flight."""
        with self._lock:
            frames, total = self._db.execute(
                "SELECT COUNT(*), COALESCE(SUM(bytes), 0) FROM queue"
            ).fetchone()
        return frames, total

    def close(self) -> None:
        """Close the database. Waits for any query running in another thread
        (a cancelled to_thread call keeps running), so it never closes under it."""
        with self._lock:
            self._db.close()
