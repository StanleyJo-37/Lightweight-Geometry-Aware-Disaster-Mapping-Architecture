"""A fake ground station for tests: the chunked /uplink protocol on httpx.MockTransport."""

import asyncio
import hashlib
import inspect
import json
import re

import httpx


class FakeGS:
    """Use `FakeGS().handler` as the handler of an httpx.MockTransport.

    `hook(request)` may return a response (or raise) before normal handling, to
    inject faults. `stored` maps (frame_seq, quality) to the package meta.
    `chunks` records (upload_id, offset, length) of every PUT that arrived.
    """

    def __init__(self, hook=None):
        self.hook = hook
        self.uploads: dict[str, dict] = {}
        self.stored: dict[tuple[int, str], dict] = {}
        self.stored_files: dict[tuple[int, str], set[str]] = {}
        self.chunks: list[tuple[str, int, int]] = []
        self.starts: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.hook and (resp := self.hook(request)) is not None:
            return resp
        path = request.url.path
        if request.method == "POST" and path.endswith("/start"):
            return self._start(json.loads(request.read()))
        if request.method == "PUT":
            return self._put(path.rsplit("/", 1)[1], int(request.url.params["offset"]), request.read())
        return httpx.Response(404)

    def _ack(self, info: dict) -> dict:
        return {
            "received": info["total_bytes"], "complete": True, "ok": True,
            "mission_id": info["mission_id"], "frame_seq": info["frame_seq"],
            "quality": info["quality"],
        }

    def _start(self, info: dict) -> httpx.Response:
        self.starts.append(info)
        uid = f"{info['mission_id']}.{info['frame_seq']}.{info['quality']}"
        if (info["frame_seq"], info["quality"]) in self.stored:
            return httpx.Response(200, json={"upload_id": uid, **self._ack(info)})
        up = self.uploads.get(uid)
        if up is None or up["info"] != info:
            up = self.uploads[uid] = {"info": info, "buf": bytearray()}
        return httpx.Response(
            200, json={"upload_id": uid, "received": len(up["buf"]), "complete": False}
        )

    def _put(self, uid: str, offset: int, data: bytes) -> httpx.Response:
        up = self.uploads[uid]
        self.chunks.append((uid, offset, len(data)))
        if offset != len(up["buf"]):
            return httpx.Response(200, json={"received": len(up["buf"]), "complete": False})
        up["buf"] += data
        info = up["info"]
        if len(up["buf"]) < info["total_bytes"]:
            return httpx.Response(200, json={"received": len(up["buf"]), "complete": False})
        blob = bytes(up["buf"])
        assert hashlib.sha256(blob).hexdigest() == info["sha256"]
        meta = json.loads(re.search(rb'name="meta"\r\n\r\n(.*?)\r\n--', blob, re.S).group(1))
        self.stored[(info["frame_seq"], info["quality"])] = meta
        self.stored_files[(info["frame_seq"], info["quality"])] = {
            n.decode() for n in re.findall(rb'name="(seg|depth|normals)"', blob)
        }
        return httpx.Response(200, json=self._ack(info))

    def per_attempt(self, handler):
        """Adapt a simple test handler to the chunked protocol.

        `handler(start_request)` is called once per upload attempt (on the
        start request, whose JSON body carries mission_id, frame_seq, quality
        and kind). It may raise, sleep (async) or return a non-200 response to
        make that attempt fail. A 200 response is ignored: the fake ground
        station does the acking.
        """

        async def wrapped(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and request.url.path.endswith("/start"):
                result = handler(request)
                if inspect.isawaitable(result):
                    result = await result
                if result is not None and result.status_code != 200:
                    return result
            # A real network round trip lets other tasks run; an in-memory one would not.
            await asyncio.sleep(0)
            return self.handler(request)

        return wrapped


def start_meta(request: httpx.Request) -> dict:
    """The package identity in a start request: mission_id, frame_seq, quality, kind."""
    return json.loads(request.read())
