"""Multipath TCP for the uplink (Linux kernel MPTCP).

httpx/httpcore always open plain TCP sockets, so this gives httpcore a network
backend that opens them with IPPROTO_MPTCP instead. Nothing else in the app
knows about it: `Uplink` picks it from config.

If the kernel cannot do MPTCP the connection silently becomes plain TCP, and
`status()` says so. If the server does not speak MPTCP the kernel falls back by
itself; `status()` reports that too (fallback flag), because then S5 would be
running on one path without anyone noticing.

Plain http only: TLS over this backend is not implemented (the drone link is
a private network).
"""

import asyncio
import errno
import os
import socket
import struct
from dataclasses import dataclass

import httpcore
import httpx

IPPROTO_MPTCP = getattr(socket, "IPPROTO_MPTCP", 262)
_SOL_MPTCP = 284
_MPTCP_INFO = 1
_FALLBACK_FLAG = 1  # MPTCP_INFO_FLAG_FALLBACK
# How long the first address may take when there is a backup to try. Enough for a slow
# link (the F3 fault has a 0.5 s delay) and one lost packet.
FIRST_TRY_S = 3.0


@dataclass(frozen=True)
class MptcpStatus:
    protocol: str  # "mptcp" or "tcp" (the kernel could not do MPTCP)
    subflows: int | None  # None for plain TCP
    fallback: bool  # an MPTCP socket that the peer forced down to one plain TCP path


def read_status(sock: socket.socket) -> MptcpStatus:
    """What this connection really is. Best effort: any failure means plain TCP."""
    try:
        if sock.getsockopt(socket.SOL_SOCKET, socket.SO_PROTOCOL) != IPPROTO_MPTCP:
            return MptcpStatus("tcp", None, False)
    except OSError:
        return MptcpStatus("tcp", None, False)
    try:
        info = sock.getsockopt(_SOL_MPTCP, _MPTCP_INFO, 64)
    except OSError as e:
        # An MPTCP socket whose peer does not speak MPTCP has become plain TCP,
        # and the kernel then refuses MPTCP_INFO.
        return MptcpStatus("mptcp", None, e.errno == errno.EOPNOTSUPP)
    subflows = info[0]  # mptcpi_subflows
    flags = struct.unpack_from("=I", info, 8)[0]
    return MptcpStatus("mptcp", subflows, bool(flags & _FALLBACK_FLAG))


def open_socket(family: int) -> socket.socket:
    """An MPTCP socket, or a plain TCP one if the kernel has no MPTCP."""
    try:
        return socket.socket(family, socket.SOCK_STREAM, IPPROTO_MPTCP)
    except OSError as e:
        if e.errno not in (errno.EPROTONOSUPPORT, errno.ENOPROTOOPT, errno.EINVAL):
            raise
        return socket.socket(family, socket.SOCK_STREAM)


async def connect_socket(loop: asyncio.AbstractEventLoop, sock: socket.socket, address) -> None:
    """`loop.sock_connect` for an address that is already resolved.

    asyncio's own resolves it again with the socket's protocol, and getaddrinfo
    refuses IPPROTO_MPTCP on older glibc (Ubuntu 24.04, the drone app's image).
    """
    try:
        sock.connect(address)
        return
    except BlockingIOError:
        pass  # in progress: the socket turns writable when it is done
    done = loop.create_future()
    loop.add_writer(sock, lambda: done.done() or done.set_result(None))
    try:
        await done
    finally:
        loop.remove_writer(sock)
    if err := sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR):
        raise OSError(err, os.strerror(err))


class _Stream(httpcore.AsyncNetworkStream):
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, sock):
        self._reader, self._writer, self._sock = reader, writer, sock

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        try:
            return await asyncio.wait_for(self._reader.read(max_bytes), timeout)
        except TimeoutError:
            raise httpcore.ReadTimeout() from None
        except OSError as e:
            raise httpcore.ReadError(str(e)) from e

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        if not buffer:
            return
        try:
            self._writer.write(buffer)
            await asyncio.wait_for(self._writer.drain(), timeout)
        except TimeoutError:
            raise httpcore.WriteTimeout() from None
        except OSError as e:
            raise httpcore.WriteError(str(e)) from e

    async def aclose(self) -> None:
        self._writer.close()
        try:
            await self._writer.wait_closed()
        except OSError:
            pass

    async def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        raise httpcore.ConnectError("TLS over the MPTCP backend is not implemented")

    def get_extra_info(self, info: str):
        if info == "socket":
            return self._sock
        return self._writer.get_extra_info(info)


class MptcpBackend(httpcore.AsyncNetworkBackend):
    def __init__(self, backup_host: str | None = None) -> None:
        self._backup_host = backup_host
        self.last: MptcpStatus | None = None
        self._sock: socket.socket | None = None

    def status(self) -> MptcpStatus | None:
        """The current connection (subflows can come and go), or the last one's
        status if it is gone. None before the first connection."""
        if self._sock is not None and self._sock.fileno() != -1:
            self.last = read_status(self._sock)
        return self.last

    async def connect_tcp(
        self, host, port, timeout=None, local_address=None, socket_options=None
    ) -> httpcore.AsyncNetworkStream:
        """Connect to `host`, or to the backup host if that does not work."""
        if self._backup_host is None:
            return await self._connect(host, port, timeout, local_address, socket_options)
        first = FIRST_TRY_S if timeout is None else min(timeout, FIRST_TRY_S)
        try:
            return await self._connect(host, port, first, local_address, socket_options)
        except (httpcore.ConnectError, httpcore.ConnectTimeout):
            return await self._connect(self._backup_host, port, timeout, local_address, socket_options)

    async def _connect(
        self, host, port, timeout, local_address, socket_options
    ) -> httpcore.AsyncNetworkStream:
        loop = asyncio.get_running_loop()
        try:
            infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError as e:
            raise httpcore.ConnectError(str(e)) from e
        error: Exception = httpcore.ConnectError(f"cannot resolve {host}")
        for family, _, _, _, address in infos:
            sock = open_socket(family)
            try:
                sock.setblocking(False)
                for option in socket_options or ():
                    sock.setsockopt(*option)
                if local_address:
                    sock.bind((local_address, 0))
                await asyncio.wait_for(connect_socket(loop, sock, address), timeout)
                reader, writer = await asyncio.open_connection(sock=sock)
            except TimeoutError:
                sock.close()
                error = httpcore.ConnectTimeout()
            except OSError as e:
                sock.close()
                error = httpcore.ConnectError(str(e))
            else:
                self._sock = sock
                self.last = read_status(sock)
                return _Stream(reader, writer, sock)
        raise error

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


class MptcpTransport(httpx.AsyncHTTPTransport):
    """httpx's normal HTTP transport with the connection pool on MptcpBackend.
    One connection is enough for the uplink, and it is kept alive between requests."""

    def __init__(self, backup_host: str | None = None) -> None:
        super().__init__(limits=httpx.Limits(max_connections=1))
        self.backend = MptcpBackend(backup_host)
        # httpx offers no hook for the network backend, so the pool is rebuilt.
        self._pool = httpcore.AsyncConnectionPool(
            max_connections=1,
            keepalive_expiry=httpx.Limits().keepalive_expiry,
            network_backend=self.backend,
        )
