import socket

import uvicorn

from .factory import create_app
from .settings import get_settings

app = create_app()

IPPROTO_MPTCP = getattr(socket, "IPPROTO_MPTCP", 262)


def listening_socket(host: str, port: int, mptcp: bool) -> socket.socket:
    """A bound, listening TCP socket; with `mptcp` a Multipath TCP one."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM, IPPROTO_MPTCP if mptcp else 0)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen()
    return sock


def main() -> None:
    """Console script entry point (`uv run app`)."""
    s = get_settings()
    sock = listening_socket(s.server.host, s.server.port, s.server.mptcp)
    uvicorn.Server(uvicorn.Config(app)).run(sockets=[sock])
