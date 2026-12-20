"""POST /uplink: receives one package from the drone (spec §6).

Stored under  <data_dir>/<mission_id>/<frame_seq>_<quality>/  with the PNGs and
meta.json. The ack is sent only after the package is on disk. A package with
the same (mission_id, frame_seq, quality) that is already stored is not stored
again, but is acked again, so the drone can safely resend after a lost ack.
"""

import asyncio
import json
import re
import shutil
from datetime import datetime, timezone
from itertools import count
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Form, HTTPException, UploadFile
from pydantic import BaseModel, ValidationError

from ..settings import Settings, get_settings

api_router = APIRouter()

Quality = Literal["high", "medium", "low"]
# Which PNGs each quality level must carry.
REQUIRED_FILES: dict[str, set[str]] = {
    "high": {"seg", "depth", "normals"},
    "medium": {"seg", "depth"},
    "low": {"seg"},
}
SAFE_ID = re.compile(r"^[A-Za-z0-9._-]+$")  # mission_id becomes a folder name
_request_counter = count(1)


class Meta(BaseModel):
    mission_id: str
    frame_seq: int
    quality: Quality
    kind: Literal["quick", "upgrade"] | None = None
    captured_at: str | None = None
    sent_at: str | None = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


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

    mission_dir = settings.data_dir / m.mission_id
    final = mission_dir / f"{m.frame_seq}_{m.quality}"
    event = "duplicate"
    size = 0
    if not final.exists():
        # Write to a temp folder, then rename, so a crash never leaves a
        # half-written package that would later be mistaken for a stored one.
        tmp = mission_dir / f".tmp_{m.frame_seq}_{m.quality}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        for name, f in uploads.items():
            if f is not None:
                data = await f.read()
                size += len(data)
                (tmp / f"{name}.png").write_bytes(data)
        (tmp / "meta.json").write_text(json.dumps(json.loads(meta), indent=2))
        tmp.rename(final)
        event = "stored"

    # Arrival log, to cross-check against the drone's logs.
    with (mission_dir / "arrivals.jsonl").open("a") as log:
        log.write(json.dumps({
            "arrived_at": arrived_at, "event": event, "frame_seq": m.frame_seq,
            "quality": m.quality, "kind": m.kind, "bytes": size,
            "captured_at": m.captured_at, "sent_at": m.sent_at,
        }) + "\n")

    return {"ok": True, "mission_id": m.mission_id, "frame_seq": m.frame_seq, "quality": m.quality}
