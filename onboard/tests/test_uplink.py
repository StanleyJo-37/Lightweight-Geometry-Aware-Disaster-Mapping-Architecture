import json

import httpx
import pytest
from fakegs import FakeGS

from app.packager.package import Package, Quality
from app.sender.uplink import Uplink

META = {"frame_seq": 3, "quality": "low", "mission_id": "m", "kind": "quick"}
PACKAGE = Package(3, Quality.LOW, {}, {"seg": b"PNGDATA" * 100})


def uplink(handler, chunk_bytes=64) -> Uplink:
    return Uplink(
        "http://gs/uplink", transport=httpx.MockTransport(handler), chunk_bytes=chunk_bytes
    )


async def test_uploads_in_chunks_and_returns_the_ack():
    gs = FakeGS()
    up = uplink(gs.handler)
    ack = await up.send(PACKAGE, META)
    assert ack["ok"] and ack["frame_seq"] == 3 and ack["quality"] == "low"
    assert gs.stored[(3, "low")] == META
    # Contiguous 64-byte chunks (the last one shorter), nothing repeated.
    offsets = [o for _, o, _ in gs.chunks]
    assert offsets == list(range(0, offsets[-1] + 1, 64)) and len(offsets) > 5
    assert gs.starts[0]["total_bytes"] == sum(n for _, _, n in gs.chunks)


def test_prepare_builds_a_multipart_blob_once():
    up = Uplink.prepare(PACKAGE, META)
    assert up.blob.startswith(b"--")
    assert b'name="meta"' in up.blob and b'name="seg"' in up.blob
    assert json.dumps(META).encode() in up.blob and b"PNGDATA" in up.blob
    assert up.size == len(up.blob) and len(up.sha256) == 64


async def test_stop_between_chunks_keeps_progress_and_resumes_from_it():
    gs = FakeGS()
    client = uplink(gs.handler)
    up = Uplink.prepare(PACKAGE, META)
    calls = 0

    def stop_after_three():
        nonlocal calls
        calls += 1
        return calls > 3

    assert await client.upload(up, stop_after_three) is None
    assert up.offset == 3 * 64 and len(gs.chunks) == 3
    assert await client.upload(up) is not None  # continues, does not start over
    assert [o for _, o, _ in gs.chunks][:4] == [0, 64, 128, 192]
    assert (3, "low") in gs.stored


async def test_resume_after_a_failed_chunk_continues_from_the_servers_count():
    fail_once = {"left": 1}

    def hook(req):
        if req.method == "PUT" and req.url.params["offset"] == "128" and fail_once["left"]:
            fail_once["left"] = 0
            raise httpx.ReadTimeout("no progress", request=req)

    gs = FakeGS(hook)
    client = uplink(gs.handler)
    up = Uplink.prepare(PACKAGE, META)
    with pytest.raises(httpx.TimeoutException):
        await client.upload(up)
    assert up.offset == 128
    assert await client.upload(up) is not None
    # The restart asked the server first and sent only what was missing.
    assert [o for _, o, _ in gs.chunks].count(0) == 1


async def test_a_new_uplink_object_resumes_a_partial_upload_from_the_server():
    gs = FakeGS()
    up = Uplink.prepare(PACKAGE, META)
    await uplink(gs.handler).upload(up, lambda: len(gs.chunks) >= 2)
    # The drone restarts with the same bytes: the server still knows the offset.
    again = Uplink.prepare(PACKAGE, META)
    again.blob, again.sha256 = up.blob, up.sha256
    await uplink(gs.handler).upload(again)
    assert [o for _, o, _ in gs.chunks][:3] == [0, 64, 128]
    assert (3, "low") in gs.stored


async def test_already_stored_package_is_acked_without_sending_chunks():
    gs = FakeGS()
    await uplink(gs.handler).send(PACKAGE, META)
    gs.chunks.clear()
    ack = await uplink(gs.handler).send(PACKAGE, META)
    assert ack["ok"] and gs.chunks == []


async def test_the_server_correcting_the_offset_is_followed():
    seen = {"jumped": False}

    def hook(req):
        # The first chunk is "lost": the server claims it has nothing.
        if req.method == "PUT" and not seen["jumped"]:
            seen["jumped"] = True
            return httpx.Response(200, json={"received": 0, "complete": False})

    gs = FakeGS(hook)
    assert await uplink(gs.handler).send(PACKAGE, META) is not None
    assert (3, "low") in gs.stored


@pytest.mark.parametrize(
    "response, text",
    [
        (httpx.Response(500), "500"),
        (httpx.Response(200, text="not json"), "not JSON"),
        (httpx.Response(200, json=[1]), "unexpected ack"),
        (httpx.Response(200, json={"complete": False}), "unexpected start response"),
    ],
)
async def test_bad_responses_are_not_delivered(response, text):
    with pytest.raises(httpx.HTTPError, match=text):
        await uplink(lambda req: response).send(PACKAGE, META)


@pytest.mark.parametrize("ack_change", [{"ok": False}, {"frame_seq": 4}, {"quality": "high"}])
async def test_an_ack_for_another_package_is_not_delivered(ack_change):
    def hook(req):
        if req.method == "PUT":
            return httpx.Response(200, json={
                "received": 1, "complete": True, "ok": True, "mission_id": "m",
                "frame_seq": 3, "quality": "low", **ack_change,
            })

    with pytest.raises(httpx.HTTPError, match="unexpected ack"):
        await uplink(FakeGS(hook).handler).send(PACKAGE, META)


async def test_a_chunk_reply_without_a_count_is_an_error_not_a_loop():
    def hook(req):
        if req.method == "PUT":
            return httpx.Response(200, json={"ok": False})

    with pytest.raises(httpx.HTTPError, match="unexpected chunk response"):
        await uplink(FakeGS(hook).handler).send(PACKAGE, META)


async def test_timeout_and_connection_errors_pass_through_as_httpx_errors():
    def timeout(req):
        raise httpx.ReadTimeout("slow", request=req)

    def refused(req):
        raise httpx.ConnectError("refused", request=req)

    with pytest.raises(httpx.TimeoutException):
        await uplink(timeout).send(PACKAGE, META)
    with pytest.raises(httpx.ConnectError):
        await uplink(refused).send(PACKAGE, META)
