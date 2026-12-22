"""Packages waiting to be sent, on disk, so they survive a crash or restart.

One row per frame. A row means "the high version of this frame is still owed".
`kind` is the lane the frame waits in:

    quick    nothing sent yet
    upgrade  already sent at medium or low, the high version still has to follow

Every quality level of a frame is stored, so the sender picks one when it sends:

    <dir>/<mission_id>/<frame_seq>/<quality>/   the PNGs and meta.json
"""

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
    kind: str
    damage_score: float
    bytes: int  # size of the high package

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
                kind         TEXT    NOT NULL,
                state        TEXT    NOT NULL DEFAULT 'pending',
                damage_score REAL    NOT NULL,
                captured_at  TEXT    NOT NULL,
                bytes        INTEGER NOT NULL,
                attempts     INTEGER NOT NULL DEFAULT 0,
                enqueued_at  TEXT    NOT NULL,
                PRIMARY KEY (mission_id, frame_seq)
            )
        """)
        self._db.execute("UPDATE queue SET state='pending' WHERE state='inflight'")
        self._db.commit()
        self.orphans_removed = self._remove_orphans()

    def _remove_orphans(self) -> int:
        """Delete frame folders that no row points to. Returns how many.

        Two crashes leave them behind: one between writing the files and
        inserting the row (a `.tmp` or finished folder with no row), and one
        between deleting the row and deleting the files in mark_acked. Rows
        are the truth: a folder with no row will never be sent.
        """
        known = {
            self.to_folder(mission_id, seq)
            for mission_id, seq in self._db.execute(
                "SELECT mission_id, frame_seq FROM queue"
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

    def to_folder(self, mission_id: str, seq: int) -> Path:
        return self._dir / mission_id / str(seq)

    def put(self, packages: dict[Quality, Package], mission_id: str) -> None:
        """Store every level of one new frame, in the quick lane.

        Files first, row last, so a crash never leaves a row without its files.
        Putting the same frame twice does nothing."""
        high = packages[Quality.HIGH]
        final = self.to_folder(mission_id, high.seq)
        if final.exists():
            return

        # Write into a temp folder next to the final one, then rename it into
        # place: the rename is atomic, so `final` is never half-written.
        tmp = final.with_name(final.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)  # leftovers from an earlier crash
        for quality, package in packages.items():
            folder = tmp / quality.value
            folder.mkdir(parents=True)
            files = {f"{name}.png": data for name, data in package.files.items()}
            files["meta.json"] = json.dumps(package.meta).encode()
            for filename, data in files.items():
                with open(folder / filename, "wb") as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())  # on disk, not just in the OS cache
        tmp.rename(final)

        with self._lock, self._db:
            self._db.execute(
                "INSERT OR IGNORE INTO queue (mission_id, frame_seq, kind, "
                "damage_score, captured_at, bytes, enqueued_at) "
                "VALUES (?, ?, 'quick', ?, ?, ?, ?)",
                (
                    mission_id, high.seq,
                    high.meta["damage"]["score"], high.meta["captured_at"],
                    high.size, clock.to_iso(clock.now()),
                ),
            )

    def next(self, kind: str, by_damage: bool = False) -> Entry | None:
        """The next frame to send from lane `kind` ("quick" or "upgrade"), or None.

        The oldest one, or with `by_damage` the one with the highest damage
        score (the oldest of those if several are equal).

        Only looks: it does not mark the frame as in flight (mark_inflight
        does that) and does not read its files.
        """
        order = "damage_score DESC, rowid" if by_damage else "rowid"
        with self._lock:
            row = self._db.execute(
                "SELECT mission_id, frame_seq, kind, damage_score, bytes "
                "FROM queue WHERE state = 'pending' AND kind = ? "
                f"ORDER BY {order} LIMIT 1",
                (kind,),
            ).fetchone()
        return Entry(*row) if row else None

    def quick_len(self) -> int:
        """New frames waiting for their first send: what the quality policy watches.

        Leaves out the frame being sent and the upgrades."""
        with self._lock:
            return self._db.execute(
                "SELECT COUNT(*) FROM queue WHERE kind = 'quick' AND state = 'pending'"
            ).fetchone()[0]

    def load(self, entry: Entry, quality: Quality) -> Package:
        """Read one quality level of a frame from disk."""
        folder = self.to_folder(entry.mission_id, entry.frame_seq) / quality.value
        meta = json.loads((folder / "meta.json").read_text())
        files = {p.stem: p.read_bytes() for p in folder.glob("*.png")}
        return Package(
            seq=entry.frame_seq,
            quality=quality,
            meta=meta,
            files=files,
        )

    def _set_state(self, entry: Entry, state: str, attempts_delta: int = 0) -> None:
        with self._lock, self._db:
            self._db.execute(
                "UPDATE queue SET state=?, attempts=attempts+? "
                "WHERE mission_id=? AND frame_seq=?",
                (state, attempts_delta, entry.mission_id, entry.frame_seq),
            )

    def requeue(self, entry: Entry) -> None:
        """A send failed: put the frame back in its lane so it is retried."""
        self._set_state(entry, "pending")

    def mark_inflight(self, entry: Entry) -> None:
        """Claim a frame for sending, so next() does not return it again."""
        self._set_state(entry, "inflight", attempts_delta=1)

    def promote_to_upgrade(self, entry: Entry) -> None:
        """A medium or low package was acked: the high version is still owed,
        so move the frame to the upgrade lane."""
        with self._lock, self._db:
            self._db.execute(
                "UPDATE queue SET kind='upgrade', state='pending' "
                "WHERE mission_id=? AND frame_seq=?",
                (entry.mission_id, entry.frame_seq),
            )

    def mark_acked(self, entry: Entry) -> None:
        """The high package was acked: delete the row, then the files.

        Row first: a crash in between leaves a folder with no row (cleaned up
        at start-up), never a row whose files are gone.
        """
        with self._lock, self._db:
            self._db.execute(
                "DELETE FROM queue WHERE mission_id=? AND frame_seq=?",
                (entry.mission_id, entry.frame_seq),
            )
        shutil.rmtree(
            self.to_folder(entry.mission_id, entry.frame_seq),
            ignore_errors=True,
        )

    def count(self) -> int:
        """How many frames are still queued (pending or in flight)."""
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM queue").fetchone()[0]

    def stats(self) -> tuple[int, int]:
        """(frames, bytes of their high packages) still queued, pending or in flight."""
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
