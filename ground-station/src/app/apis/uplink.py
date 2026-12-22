"""The drone's uplink (spec §6): one-shot POST /uplink and resumable chunked upload.

Chunked upload (what the drone uses):

    POST /uplink/start          open (or resume) an upload of one package
    PUT  /uplink/{id}?offset=N  append raw bytes at offset N
    GET  /uplink/{id}           how much has arrived

A package is one blob: the multipart body (a `meta` field plus the PNG parts).
The drone uploads it in chunks. When the last byte arrives the server checks
the sha256, parses the blob, stores the package and returns the ack in the
same response as that last chunk. Partial uploads live in
<data_dir>/.uploads/<upload_id>/ until complete, so a dropped link or a
restarted drone resumes from `received`.

Storing (both ways): stored under  <data_dir>/<mission_id>/<frame_seq>_<quality>/
with the PNGs and meta.json. The ack is sent only after the package is on
disk. A package whose frame is already stored at the same or a better quality
is not stored again, but is acked again, so the drone can safely resend after
a lost ack.
"""

import asyncio
import hashlib
import io
import json
import re
import shutil
from datetime import datetime, timezone
from itertools import count
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, Field, ValidationError
from python_multipart import parse_form

from ..settings import Settings, get_settings

api_router = APIRouter()

Quality = Literal["high", "medium", "low"]
QUALITY_ORDER = {"low": 1, "medium": 2, "high": 3}
# Which PNGs each quality level must carry.
REQUIRED_FILES: dict[str, set[str]] = {
    "high": {"seg", "depth", "normals"},
    "medium": {"seg", "depth"},
    "low": {"seg"},
}
SAFE_ID = re.compile(r"^[A-Za-z0-9._-]+$")  # mission_id and upload_id become folder names
SHA256 = re.compile(r"^[0-9a-f]{64}$")
_request_counter = count(1)
_frame_locks: dict[tuple[str, int], asyncio.Lock] = {}
# One lock per chunked upload: check-offset-then-append must not interleave
# when the drone has several chunks in flight.
_upload_locks: dict[str, asyncio.Lock] = {}


class Meta(BaseModel):
    mission_id: str
    frame_seq: int
    quality: Quality
    kind: Literal["quick", "upgrade"] | None = None
    captured_at: str | None = None
    sent_at: str | None = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _frame_lock(mission_id: str, seq: int) -> asyncio.Lock:
    # One lock per frame so requests for the same frame are handled one at a
    # time (spec §3). Different frames, and the same frame number in another
    # mission, proceed concurrently.
    return _frame_locks.setdefault((mission_id, seq), asyncio.Lock())


async def _store_package(
    settings: Settings, m: Meta, meta: str, files: dict[str, bytes], arrived_at: str
) -> str:
    """Store one package unless the frame already has this quality or better.
    Returns the arrival event: stored, upgraded, duplicate or ignored."""
    async with _frame_lock(m.mission_id, m.frame_seq):
        mission_dir = settings.data_dir / m.mission_id
        mission_dir.mkdir(parents=True, exist_ok=True)

        # Check if a version of this frame is already stored.
        # Frame folders are named <frame_seq>_<quality>, so a frame's versions can
        # have different suffixes: 5_low, 5_medium, 5_high.
        existing_dirs = sorted(mission_dir.glob(f"{m.frame_seq}_*"), key=lambda p: p.name)
        existing_quality = (
            existing_dirs[-1].name.split("_")[-1] if existing_dirs else None
        )

        event = "duplicate"
        size = 0
        # Determine if we should store this package.
        should_store = False
        if existing_quality is None:
            should_store = True
            event = "stored"
        elif QUALITY_ORDER[m.quality] > QUALITY_ORDER[existing_quality]:
            should_store = True
            event = "upgraded"
        elif QUALITY_ORDER[m.quality] < QUALITY_ORDER[existing_quality]:
            # A worse package never replaces a better one, so keep the stored version.
            event = "ignored"

        if should_store:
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

            if event == "upgraded":
                # Replace all files of the stored version of the frame.
                for old in existing_dirs:
                    shutil.rmtree(old)

            tmp.rename(final)

        _log_arrival(settings, m, event, size, arrived_at)
    return event


def _log_arrival(settings: Settings, m: Meta, event: str, size: int, arrived_at: str) -> None:
    """Arrival log, to cross-check against the drone's logs."""
    mission_dir = settings.data_dir / m.mission_id
    mission_dir.mkdir(parents=True, exist_ok=True)
    with (mission_dir / "arrivals.jsonl").open("a") as log:
        log.write(json.dumps({
            "arrived_at": arrived_at, "event": event, "frame_seq": m.frame_seq,
            "quality": m.quality, "kind": m.kind, "bytes": size,
            "captured_at": m.captured_at, "sent_at": m.sent_at,
        }) + "\n")


@api_router.post("/uplink")
async def uplink(
    meta: Annotated[str, Form()],
    seg: UploadFile | None = None,
    depth: UploadFile | None = None,
    normals: UploadFile | None = None,
    settings: Settings = Depends(get_settings),
) -> dict:
    arrived_at = _now()
    if settings.delay_s:
        await asyncio.sleep(settings.delay_s)
    if settings.fail_every and next(_request_counter) % settings.fail_every == 0:
        raise HTTPException(503, "injected failure")

    try:
        m = Meta.model_validate_json(meta)
    except ValidationError as e:
        raise HTTPException(422, f"bad meta: {e.errors(include_url=False)}")
    if not SAFE_ID.match(m.mission_id):
        raise HTTPException(422, "mission_id may only contain letters, digits, . _ -")

    uploads = {"seg": seg, "depth": depth, "normals": normals}
    present = {name for name, f in uploads.items() if f is not None}
    if present != REQUIRED_FILES[m.quality]:
        raise HTTPException(
            422, f"{m.quality} needs exactly {sorted(REQUIRED_FILES[m.quality])}, got {sorted(present)}"
        )

    files = {name: await f.read() for name, f in uploads.items() if f is not None}
    await _store_package(settings, m, meta, files, arrived_at)

    return {"ok": True, "mission_id": m.mission_id, "frame_seq": m.frame_seq, "quality": m.quality}


# --- resumable chunked upload ---------------------------------------------


class StartRequest(BaseModel):
    mission_id: str
    frame_seq: int
    quality: Quality
    kind: Literal["quick", "upgrade"] | None = None
    total_bytes: int = Field(gt=0)
    sha256: str


def _upload_dir(settings: Settings, upload_id: str) -> Path:
    return settings.data_dir / ".uploads" / upload_id


def _received(folder: Path) -> int:
    part = folder / "blob.part"
    return part.stat().st_size if part.exists() else 0


def _ack(info: dict) -> dict:
    return {
        "received": info["total_bytes"], "complete": True, "ok": True,
        "mission_id": info["mission_id"], "frame_seq": info["frame_seq"], "quality": info["quality"],
    }


async def inject_faults(settings: Settings = Depends(get_settings)) -> None:
    """Fault injection for tests, applied to every chunked-upload request."""
    if settings.delay_s:
        await asyncio.sleep(settings.delay_s)
    if settings.fail_every and next(_request_counter) % settings.fail_every == 0:
        raise HTTPException(503, "injected failure")


@api_router.post("/uplink/start", dependencies=[Depends(inject_faults)])
async def start(req: StartRequest, settings: Settings = Depends(get_settings)) -> dict:
    if not SAFE_ID.match(req.mission_id):
        raise HTTPException(422, "mission_id may only contain letters, digits, . _ -")
    if not SHA256.match(req.sha256):
        raise HTTPException(422, "sha256 must be 64 lowercase hex characters")

    # Deterministic id, so the same package always maps to the same upload.
    upload_id = f"{req.mission_id}.{req.frame_seq}.{req.quality}"
    info = req.model_dump()
    folder = _upload_dir(settings, upload_id)

    # Already stored at this quality or better: nothing to upload, the drone
    # gets its ack right away.
    mission_dir = settings.data_dir / req.mission_id
    for existing in mission_dir.glob(f"{req.frame_seq}_*"):
        quality = existing.name.split("_")[-1]
        if QUALITY_ORDER.get(quality, 0) >= QUALITY_ORDER[req.quality]:
            event = "duplicate" if quality == req.quality else "ignored"
            m = Meta(mission_id=req.mission_id, frame_seq=req.frame_seq,
                     quality=req.quality, kind=req.kind)
            _log_arrival(settings, m, event, 0, _now())
            return {"upload_id": upload_id, **_ack(info)}

    info_file = folder / "info.json"
    if info_file.exists() and json.loads(info_file.read_text()) != info:
        # Same package id but different bytes (the drone rebuilt it): the
        # partial data is useless, start over.
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    info_file.write_text(json.dumps(info))
    return {"upload_id": upload_id, "received": _received(folder), "complete": (folder / "done").exists()}


@api_router.get("/uplink/{upload_id}")
async def status(upload_id: str, settings: Settings = Depends(get_settings)) -> dict:
    if not SAFE_ID.match(upload_id):
        raise HTTPException(422, "bad upload_id")
    folder = _upload_dir(settings, upload_id)
    info_file = folder / "info.json"
    if not info_file.exists():
        raise HTTPException(404, "unknown upload")
    if (folder / "done").exists():
        return {"received": json.loads(info_file.read_text())["total_bytes"], "complete": True}
    return {"received": _received(folder), "complete": False}


@api_router.put("/uplink/{upload_id}", dependencies=[Depends(inject_faults)])
async def put_chunk(
    upload_id: str,
    request: Request,
    offset: Annotated[int, Query(ge=0)],
    settings: Settings = Depends(get_settings),
) -> dict:
    arrived_at = _now()
    if not SAFE_ID.match(upload_id):
        raise HTTPException(422, "bad upload_id")
    folder = _upload_dir(settings, upload_id)
    chunk = await request.body()

    async with _upload_locks.setdefault(upload_id, asyncio.Lock()):
        info_file = folder / "info.json"
        if not info_file.exists():
            raise HTTPException(404, "unknown upload (call /uplink/start first)")
        info = json.loads(info_file.read_text())
        if (folder / "done").exists():
            return _ack(info)  # a late or repeated chunk: just ack again

        received = _received(folder)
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
            m, meta, files = _parse_blob(blob, info)
        except ValueError as e:
            (folder / "blob.part").unlink()
            raise HTTPException(422, str(e))
        await _store_package(settings, m, meta, files, arrived_at)
        (folder / "blob.part").unlink()
        (folder / "done").touch()  # info.json stays, so GET can still answer
        return _ack(info)


def _parse_blob(blob: bytes, info: dict) -> tuple[Meta, str, dict[str, bytes]]:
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
