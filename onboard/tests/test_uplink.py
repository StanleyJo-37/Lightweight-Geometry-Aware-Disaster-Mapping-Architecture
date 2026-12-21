import json

import httpx
import pytest

from app.packager.package import Package, Quality
from app.sender.uplink import Uplink

META = {"frame_seq": 3, "quality": "low", "mission_id": "m"}
PACKAGE = Package(3, Quality.LOW, {}, {"seg": b"PNGDATA"})
ACK = {"ok": True, "mission_id": "m", "frame_seq": 3, "quality": "low"}


def uplink(handler) -> Uplink:
    return Uplink("http://gs/uplink", transport=httpx.MockTransport(handler))


async def test_sends_meta_and_files_and_returns_ack():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["type"] = req.headers["content-type"]
        seen["body"] = req.read()
        return httpx.Response(200, json=ACK)

    assert await uplink(handler).send(PACKAGE, META) == ACK
    assert seen["type"].startswith("multipart/form-data")
    assert b'name="meta"' in seen["body"] and b'name="seg"' in seen["body"]
    assert json.dumps(META).encode() in seen["body"]
    assert b"PNGDATA" in seen["body"]


@pytest.mark.parametrize(
    "response, text",
    [
        (httpx.Response(500), "500"),
        (httpx.Response(200, text="not json"), "not JSON"),
        (httpx.Response(200, json={**ACK, "ok": False}), "unexpected ack"),
        (httpx.Response(200, json={**ACK, "frame_seq": 4}), "unexpected ack"),
        (httpx.Response(200, json={**ACK, "quality": "high"}), "unexpected ack"),
        (httpx.Response(200, json=[1]), "unexpected ack"),
    ],
)
async def test_bad_responses_are_not_delivered(response, text):
    with pytest.raises(httpx.HTTPError, match=text):
        await uplink(lambda req: response).send(PACKAGE, META)


async def test_timeout_and_connection_errors_pass_through_as_httpx_errors():
    def timeout(req):
        raise httpx.ReadTimeout("slow", request=req)

    def refused(req):
        raise httpx.ConnectError("refused", request=req)

    with pytest.raises(httpx.TimeoutException):
        await uplink(timeout).send(PACKAGE, META)
    with pytest.raises(httpx.ConnectError):
        await uplink(refused).send(PACKAGE, META)
