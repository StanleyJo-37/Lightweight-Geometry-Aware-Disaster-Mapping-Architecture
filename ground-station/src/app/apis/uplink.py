"""The drone's uplink (spec §6): one-shot POST /uplink and resumable chunked upload.

Chunked upload (what the drone uses):

    POST /uplink/start          open (or resume) an upload of one package
    PUT  /uplink/{id}?offset=N  append raw bytes at offset N
    GET  /uplink/{id}           how much has arrived

A package is one blob: the multipart body (a `meta` field plus the PNG parts).
The drone uploads it in chunks. When the last byte arrives the server checks
the sha256, parses the blob, stores the package and returns the ack in the
same response as that last chunk. See `uploads.py` for the partial uploads and
`storage.py` for where packages go.

Storing (both ways): stored under  <data_dir>/<mission_id>/<frame_seq>_<quality>/
with the PNGs and meta.json. The ack is sent only after the package is on
disk. A package whose frame is already stored at the same or a better quality
is not stored again, but is acked again, so the drone can safely resend after
a lost ack.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request, UploadFile
from pydantic import ValidationError

from ..dependencies import ArrivedAt, PackageStoreDep, UploadStoreDep
from ..faults import inject_faults
from ..models import REQUIRED_FILES, Meta, StartRequest
from ..uploads import check_ids

api_router = APIRouter()


@api_router.post("/uplink", dependencies=[Depends(inject_faults)])
async def uplink(
    meta: Annotated[str, Form()],
    arrived_at: ArrivedAt,
    packages: PackageStoreDep,
    seg: UploadFile | None = None,
    depth: UploadFile | None = None,
    normals: UploadFile | None = None,
) -> dict:
    try:
        m = Meta.model_validate_json(meta)
    except ValidationError as e:
        raise HTTPException(422, f"bad meta: {e.errors(include_url=False)}")
    check_ids(m.mission_id)

    uploads = {"seg": seg, "depth": depth, "normals": normals}
    present = {name for name, f in uploads.items() if f is not None}
    if present != REQUIRED_FILES[m.quality]:
        raise HTTPException(
            422, f"{m.quality} needs exactly {sorted(REQUIRED_FILES[m.quality])}, got {sorted(present)}"
        )

    files = {name: await f.read() for name, f in uploads.items() if f is not None}
    await packages.store(m, meta, files, arrived_at)

    return {"ok": True, "mission_id": m.mission_id, "frame_seq": m.frame_seq, "quality": m.quality}


@api_router.post("/uplink/start", dependencies=[Depends(inject_faults)])
async def start(req: StartRequest, uploads: UploadStoreDep) -> dict:
    return uploads.start(req)


@api_router.get("/uplink/{upload_id}")
async def status(upload_id: str, uploads: UploadStoreDep) -> dict:
    return uploads.status(upload_id)


@api_router.put("/uplink/{upload_id}", dependencies=[Depends(inject_faults)])
async def put_chunk(
    upload_id: str,
    request: Request,
    offset: Annotated[int, Query(ge=0)],
    arrived_at: ArrivedAt,
    uploads: UploadStoreDep,
) -> dict:
    return await uploads.put_chunk(upload_id, offset, await request.body(), arrived_at)
