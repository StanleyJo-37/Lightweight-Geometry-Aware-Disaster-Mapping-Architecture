"""Resumable chunked uploads: partial packages waiting for their last byte.

A package is one blob, the multipart body (a `meta` field plus the PNG parts).
Partial uploads live in <data_dir>/.uploads/<upload_id>/:

    info.json   what the start request promised (kept after completion)
    blob.part   the bytes received so far
    done        marker: the package is stored and acked
"""

import hashlib
import io
import json
import shutil
from pathlib import Path

from fastapi import HTTPException
from pydantic import ValidationError
from python_multipart import parse_form

from .clock import now_iso
from .models import REQUIRED_FILES, SAFE_ID, SHA256, Meta, StartRequest
from .storage import Locks, PackageStore


def parse_blob(blob: bytes, info: dict) -> tuple[Meta, str, dict[str, bytes]]:
    """Split the multipart blob into its meta and PNG parts, and check them
    against what the start request promised."""
    first_line = blob.split(b"\r\n", 1)[0]
    if not first_line.startswith(b"--"):
        raise ValueError("blob is not a multipart body")
    fields: dict[str, bytes] = {}
    files: dict[str, bytes] = {}

    def on_field(field) -> None:
        fields[field.field_name.decode()] = field.value or b""

    def on_file(file) -> None:
        file.file_object.seek(0)
        files[file.field_name.decode()] = file.file_object.read()

    headers = {"Content-Type": b"multipart/form-data; boundary=" + first_line[2:]}
    try:
        parse_form(headers, io.BytesIO(blob), on_field, on_file)
    except Exception as e:  # malformed multipart
        raise ValueError(f"cannot parse blob: {e}") from e
    if "meta" not in fields:
        raise ValueError("blob has no meta field")
    meta = fields["meta"].decode()
    try:
        m = Meta.model_validate_json(meta)
    except ValidationError as e:
        raise ValueError(f"bad meta: {e.errors(include_url=False)}") from e
    for key in ("mission_id", "frame_seq", "quality"):
        if getattr(m, key) != info[key]:
            raise ValueError(f"meta {key} does not match the upload")
    if set(files) != REQUIRED_FILES[m.quality]:
        raise ValueError(
            f"{m.quality} needs exactly {sorted(REQUIRED_FILES[m.quality])}, got {sorted(files)}"
        )
    return m, meta, files


def _ack(info: dict) -> dict:
    return {
        "received": info["total_bytes"], "complete": True, "ok": True,
        "mission_id": info["mission_id"], "frame_seq": info["frame_seq"], "quality": info["quality"],
    }


def check_ids(mission_id: str) -> None:
    if not SAFE_ID.match(mission_id):
        raise HTTPException(422, "mission_id may only contain letters, digits, . _ -")


class UploadStore:
    def __init__(self, packages: PackageStore, locks: Locks) -> None:
        self._packages = packages
        self._locks = locks
        self._root = packages.data_dir / ".uploads"

    def _folder(self, upload_id: str) -> Path:
        if not SAFE_ID.match(upload_id):
            raise HTTPException(422, "bad upload_id")
        return self._root / upload_id

    @staticmethod
    def _received(folder: Path) -> int:
        part = folder / "blob.part"
        return part.stat().st_size if part.exists() else 0

    def start(self, req: StartRequest) -> dict:
        """Open an upload, or find where an interrupted one stopped."""
        check_ids(req.mission_id)
        if not SHA256.match(req.sha256):
            raise HTTPException(422, "sha256 must be 64 lowercase hex characters")

        # Deterministic id, so the same package always maps to the same upload.
        upload_id = f"{req.mission_id}.{req.frame_seq}.{req.quality}"
        info = req.model_dump()
        folder = self._folder(upload_id)

        # Already stored at this quality or better: nothing to upload, the drone
        # gets its ack right away.
        event = self._packages.covered_by(req.mission_id, req.frame_seq, req.quality)
        if event is not None:
            m = Meta(mission_id=req.mission_id, frame_seq=req.frame_seq,
                     quality=req.quality, kind=req.kind)
            self._packages.log_arrival(m, event, 0, now_iso())
            return {"upload_id": upload_id, **_ack(info)}

        info_file = folder / "info.json"
        if info_file.exists() and json.loads(info_file.read_text()) != info:
            # Same package id but different bytes (the drone rebuilt it): the
            # partial data is useless, start over.
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)
        info_file.write_text(json.dumps(info))
        return {
            "upload_id": upload_id,
            "received": self._received(folder),
            "complete": (folder / "done").exists(),
        }

    def status(self, upload_id: str) -> dict:
        folder = self._folder(upload_id)
        info_file = folder / "info.json"
        if not info_file.exists():
            raise HTTPException(404, "unknown upload")
        if (folder / "done").exists():
            return {"received": json.loads(info_file.read_text())["total_bytes"], "complete": True}
        return {"received": self._received(folder), "complete": False}

    async def put_chunk(self, upload_id: str, offset: int, chunk: bytes, arrived_at: str) -> dict:
        """Append a chunk at `offset`. The last chunk verifies, stores and acks."""
        folder = self._folder(upload_id)
        async with self._locks.upload(upload_id):
            info_file = folder / "info.json"
            if not info_file.exists():
                raise HTTPException(404, "unknown upload (call /uplink/start first)")
            info = json.loads(info_file.read_text())
            if (folder / "done").exists():
                return _ack(info)  # a late or repeated chunk: just ack again

            received = self._received(folder)
            if offset != received:
                # Out of order or a repeat: tell the drone where to continue.
                return {"received": received, "complete": False}
            if received + len(chunk) > info["total_bytes"]:
                raise HTTPException(422, "chunk goes past total_bytes")

            with (folder / "blob.part").open("ab") as f:
                f.write(chunk)
            received += len(chunk)
            if received < info["total_bytes"]:
                return {"received": received, "complete": False}

            # Last chunk: verify, parse, store, ack.
            blob = (folder / "blob.part").read_bytes()
            if hashlib.sha256(blob).hexdigest() != info["sha256"]:
                (folder / "blob.part").unlink()
                raise HTTPException(409, "sha256 mismatch, upload discarded; restart from 0")
            try:
                m, meta, files = parse_blob(blob, info)
            except ValueError as e:
                (folder / "blob.part").unlink()
                raise HTTPException(422, str(e)) from e
            await self._packages.store(m, meta, files, arrived_at)
            (folder / "blob.part").unlink()
            (folder / "done").touch()  # info.json stays, so status can still answer
            return _ack(info)
