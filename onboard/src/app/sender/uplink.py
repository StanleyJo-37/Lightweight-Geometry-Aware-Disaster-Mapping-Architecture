"""Sends one package to the ground station and returns its ack.

No queueing, retrying or decisions here: those belong to the sender. A send
either returns the ack or raises httpx.HTTPError (timeout, connection error,
bad status, or an ack that isn't for this package). Catch httpx.HTTPError.
"""

import json

import httpx

from app.packager.package import Package


class Uplink:
    def __init__(
        self,
        url: str,
        timeout_s: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self._url = url
        # One client for the whole mission, so connections are reused.
        # `transport` is the seam for tests (and, later, the MPTCP backend).
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s), transport=transport
        )

    async def send(self, package: Package, meta: dict) -> dict:
        """POST one package. Returns the ack dict, or raises httpx.HTTPError.

        `meta` is the complete uplink meta (the sender adds mission_id, kind,
        sent_at, ... to package.meta before calling).
        """
        files = {
            name: (f"{name}.png", data, "image/png")
            for name, data in package.files.items()
        }
        resp = await self._client.post(
            self._url, data={"meta": json.dumps(meta)}, files=files
        )
        resp.raise_for_status()  # non-2xx -> httpx.HTTPStatusError
        try:
            ack = resp.json()
        except ValueError as e:
            raise httpx.DecodingError("ack is not JSON", request=resp.request) from e
        # Only an explicit ack for THIS package counts as delivered.
        if (
            not isinstance(ack, dict)
            or ack.get("ok") is not True
            or ack.get("frame_seq") != meta["frame_seq"]
            or ack.get("quality") != meta["quality"]
        ):
            raise httpx.HTTPError(f"unexpected ack: {ack}")
        return ack

    async def aclose(self) -> None:
        await self._client.aclose()
