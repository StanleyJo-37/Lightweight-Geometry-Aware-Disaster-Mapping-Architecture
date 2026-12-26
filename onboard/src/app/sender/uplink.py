"""Uploads one package to the ground station in resumable chunks.

The package is serialized once into a single multipart blob (a `meta` field
plus the PNG parts) and sent with:

    POST <url>/start             -> {upload_id, received, complete, ...}
    PUT  <url>/{id}?offset=N     -> {received, complete, ...}  (ack on the last chunk)

No queueing, retrying or level decisions here: those belong to the sender.
An upload either returns the ack, returns None (the caller asked it to stop,
and the progress is kept in the Upload) or raises httpx.HTTPError (timeout,
connection error, bad status, or an ack that isn't for this package).
Catch httpx.HTTPError.
"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass

import httpx

from app.packager.package import Package
from app.sender.mptcp import MptcpStatus, MptcpTransport
from app.utils import clock


# Fixed for now. Small chunks keep a pause or interrupt cheap: one chunk at
# 256 kbps takes about 0.5 s. Tests pass a smaller size to the constructor.
CHUNK_BYTES = 16 * 1024


@dataclass
class Upload:
    """One package on its way. Keep it to resume: it holds the exact bytes
    (the server checks their sha256), how far the server got, and how long
    the sending itself took."""

    package: Package
    meta: dict
    blob: bytes
    sha256: str
    upload_id: str | None = None
    offset: int = 0  # bytes the server has confirmed
    active_s: float = 0.0  # time spent in requests, not counting pauses

    @property
    def size(self) -> int:
        return len(self.blob)


class Uplink:
    def __init__(
        self,
        url: str,
        timeout_s: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
        chunk_bytes: int = CHUNK_BYTES,
        mptcp: bool = False,
        mptcp_backup_host: str | None = None,
    ):
        self._url = url.rstrip("/")
        self._chunk_bytes = chunk_bytes
        # One client for the whole mission, so the connection is kept alive.
        # `transport` is the seam for tests. `mptcp` opens the connection with
        # Linux kernel MPTCP (see sender/mptcp.py) unless a transport is given.
        self._mptcp = None
        if mptcp and transport is None:
            transport = self._mptcp = MptcpTransport(mptcp_backup_host)
        # With one request at a time, this timeout is the "no progress" timeout:
        # each chunk must be confirmed within timeout_s.
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s), transport=transport
        )

    @staticmethod
    def prepare(package: Package, meta: dict) -> Upload:
        """Serialize the package once. `meta` is the complete uplink meta
        (mission_id, kind, sent_at, ...). Reuse the Upload to resume: a rebuilt
        blob has other bytes (sent_at), so the server would start over."""
        files = {
            name: (f"{name}.png", data, "image/png")
            for name, data in package.files.items()
        }
        blob = httpx.Request(
            "POST", "http://blob", data={"meta": json.dumps(meta)}, files=files
        ).read()
        return Upload(package, meta, blob, hashlib.sha256(blob).hexdigest())

    async def send(self, package: Package, meta: dict) -> dict:
        """Prepare and upload in one go. Returns the ack."""
        ack = await self.upload(self.prepare(package, meta))
        assert ack is not None  # no stop callback, so it ran to the end
        return ack

    async def upload(
        self, up: Upload, should_stop: Callable[[], bool] | None = None
    ) -> dict | None:
        """Send what the server is missing. Returns the ack, or None if
        `should_stop()` said so (checked before each chunk; `up` keeps its
        progress, call upload again to continue)."""
        started = clock.monotonic()
        resp = await self._client.post(
            f"{self._url}/start",
            json={
                "mission_id": up.meta["mission_id"],
                "frame_seq": up.meta["frame_seq"],
                "quality": up.meta["quality"],
                "kind": up.meta.get("kind"),
                "total_bytes": up.size,
                "sha256": up.sha256,
            },
        )
        up.active_s += clock.monotonic() - started
        body = self._json(resp)
        up.upload_id = body.get("upload_id")
        if not up.upload_id:
            raise httpx.HTTPError(f"unexpected start response: {body}")
        up.offset = body.get("received", up.size)

        while not body.get("complete"):
            if should_stop is not None and should_stop():
                return None
            started = clock.monotonic()
            resp = await self._client.put(
                f"{self._url}/{up.upload_id}",
                params={"offset": up.offset},
                content=up.blob[up.offset : up.offset + self._chunk_bytes],
            )
            up.active_s += clock.monotonic() - started
            body = self._json(resp)
            if not body.get("complete") and not isinstance(body.get("received"), int):
                raise httpx.HTTPError(f"unexpected chunk response: {body}")
            # Trust the server's count: it corrects us after a gap or a repeat.
            up.offset = body.get("received", up.offset)
        return self._check_ack(body, up.meta)

    @staticmethod
    def _json(resp: httpx.Response) -> dict:
        resp.raise_for_status()  # non-2xx -> httpx.HTTPStatusError
        try:
            body = resp.json()
        except ValueError as e:
            raise httpx.DecodingError("ack is not JSON", request=resp.request) from e
        if not isinstance(body, dict):
            raise httpx.HTTPError(f"unexpected ack: {body}")
        return body

    @staticmethod
    def _check_ack(ack: dict, meta: dict) -> dict:
        # Only an explicit ack for THIS package counts as delivered.
        if (
            ack.get("ok") is not True
            or ack.get("frame_seq") != meta["frame_seq"]
            or ack.get("quality") != meta["quality"]
        ):
            raise httpx.HTTPError(f"unexpected ack: {ack}")
        return ack

    def transport_status(self) -> MptcpStatus | None:
        """Protocol and subflow count of the uplink connection (MPTCP only)."""
        return self._mptcp.backend.status() if self._mptcp else None

    async def aclose(self) -> None:
        await self._client.aclose()
