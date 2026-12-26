import asyncio
import errno
import socket

import httpx
import pytest

from app.sender import mptcp
from app.sender.mptcp import IPPROTO_MPTCP, MptcpTransport


def kernel_has_mptcp() -> bool:
    try:
        socket.socket(socket.AF_INET, socket.SOCK_STREAM, IPPROTO_MPTCP).close()
        return True
    except OSError:
        return False


needs_mptcp = pytest.mark.skipif(not kernel_has_mptcp(), reason="kernel has no MPTCP")


async def serve(protocol: int, delay: float = 0.0):
    """A tiny keep-alive HTTP server on a loopback port. Returns (server, port, accepted)."""
    accepted = []

    async def handle(reader, writer):
        accepted.append(1)
        try:
            while await reader.readuntil(b"\r\n\r\n"):
                if delay:
                    await asyncio.sleep(delay)
                body = b'{"ok": true}'
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    b"Content-Length: %d\r\n\r\n%s" % (len(body), body)
                )
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM, protocol)
    sock.bind(("127.0.0.1", 0))
    server = await asyncio.start_server(handle, sock=sock)
    return server, sock.getsockname()[1], accepted


@needs_mptcp
async def test_connects_over_mptcp_with_a_subflow_and_reuses_the_connection():
    server, port, accepted = await serve(IPPROTO_MPTCP)
    transport = MptcpTransport()
    async with httpx.AsyncClient(transport=transport) as client:
        for _ in range(3):
            assert (await client.get(f"http://127.0.0.1:{port}/")).json() == {"ok": True}
        status = transport.backend.status()
    server.close()
    assert (status.protocol, status.fallback) == ("mptcp", False)
    assert status.subflows >= 1
    assert len(accepted) == 1  # one keep-alive connection for all three requests


@needs_mptcp
async def test_a_peer_without_mptcp_is_reported_as_fallback():
    server, port, _ = await serve(socket.IPPROTO_TCP)
    transport = MptcpTransport()
    async with httpx.AsyncClient(transport=transport) as client:
        assert (await client.get(f"http://127.0.0.1:{port}/")).status_code == 200
        status = transport.backend.status()
    server.close()
    assert status.protocol == "mptcp" and status.fallback is True


async def test_refused_connection_is_an_httpx_error():
    port = socket.socket()
    port.bind(("127.0.0.1", 0))
    free = port.getsockname()[1]
    port.close()
    async with httpx.AsyncClient(transport=MptcpTransport()) as client:
        with pytest.raises(httpx.ConnectError):
            await client.get(f"http://127.0.0.1:{free}/")


@needs_mptcp
async def test_a_silent_server_is_a_read_timeout():
    server, port, _ = await serve(IPPROTO_MPTCP, delay=2.0)
    async with httpx.AsyncClient(transport=MptcpTransport(), timeout=0.2) as client:
        with pytest.raises(httpx.ReadTimeout):
            await client.get(f"http://127.0.0.1:{port}/")
    server.close()


def test_a_kernel_without_mptcp_gives_a_plain_tcp_socket(monkeypatch):
    real = socket.socket

    def no_mptcp(family=-1, type=-1, proto=-1, *args, **kwargs):
        if proto == IPPROTO_MPTCP:
            raise OSError(errno.EPROTONOSUPPORT, "no mptcp")
        return real(family, type, proto, *args, **kwargs)

    monkeypatch.setattr(mptcp.socket, "socket", no_mptcp)
    sock = mptcp.open_socket(socket.AF_INET)
    assert mptcp.read_status(sock) == mptcp.MptcpStatus("tcp", None, False)
    sock.close()


def test_other_socket_errors_are_not_hidden(monkeypatch):
    def broken(*args, **kwargs):
        raise OSError(errno.EMFILE, "too many open files")

    monkeypatch.setattr(mptcp.socket, "socket", broken)
    with pytest.raises(OSError):
        mptcp.open_socket(socket.AF_INET)


@needs_mptcp
async def test_connects_where_getaddrinfo_does_not_know_mptcp(monkeypatch):
    # glibc in Ubuntu 24.04 (the drone app's image) refuses IPPROTO_MPTCP.
    real = socket.getaddrinfo

    def older_glibc(host, port, family=0, type=0, proto=0, flags=0):
        if proto == IPPROTO_MPTCP:
            raise socket.gaierror(socket.EAI_SOCKTYPE, "ai_socktype not supported")
        return real(host, port, family, type, proto, flags)

    monkeypatch.setattr(socket, "getaddrinfo", older_glibc)
    server, port, _ = await serve(IPPROTO_MPTCP)
    async with server, httpx.AsyncClient(transport=MptcpTransport()) as client:
        assert (await client.get(f"http://127.0.0.1:{port}/")).status_code == 200


@needs_mptcp
async def test_a_dead_first_address_falls_back_to_the_backup(monkeypatch):
    server, port, _ = await serve(IPPROTO_MPTCP)  # on 127.0.0.1 only
    async with server, httpx.AsyncClient(transport=MptcpTransport("127.0.0.1")) as client:
        # Nothing listens on 127.0.0.2: refused at once.
        assert (await client.get(f"http://127.0.0.2:{port}/")).status_code == 200

    # The same when the first address does not answer at all.
    monkeypatch.setattr(mptcp, "FIRST_TRY_S", 0.1)
    real = mptcp.connect_socket

    async def silent(loop, sock, address):
        if address[0] == "127.0.0.2":
            await asyncio.sleep(60)
        await real(loop, sock, address)

    monkeypatch.setattr(mptcp, "connect_socket", silent)
    server, port, _ = await serve(IPPROTO_MPTCP)
    async with server, httpx.AsyncClient(transport=MptcpTransport("127.0.0.1")) as client:
        assert (await client.get(f"http://127.0.0.2:{port}/")).status_code == 200


@needs_mptcp
async def test_without_a_backup_a_dead_address_is_an_error():
    server, port, _ = await serve(IPPROTO_MPTCP)
    async with server, httpx.AsyncClient(transport=MptcpTransport()) as client:
        with pytest.raises(httpx.ConnectError):
            await client.get(f"http://127.0.0.2:{port}/")
