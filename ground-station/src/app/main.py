import socket

import uvicorn

from .factory import create_app
from .settings import get_settings

app = create_app()

IPPROTO_MPTCP = getattr(socket, "IPPROTO_MPTCP", 262)

# Seconds without a request before a connection is closed. When a path goes down, MPTCP
# needs 4 to 5 s to resend what was stuck on it over the other one, and the server hears
# nothing meanwhile: at uvicorn's 5 s it could close the connection just before that.
KEEP_ALIVE_S = 5
KEEP_ALIVE_MPTCP_S = 75


def listening_socket(host: str, port: int, mptcp: bool) -> socket.socket:
    """A bound, listening TCP socket; with `mptcp` a Multipath TCP one."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM, IPPROTO_MPTCP if mptcp else 0)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen()
    return sock


def server_config(mptcp: bool) -> uvicorn.Config:
    return uvicorn.Config(app, timeout_keep_alive=KEEP_ALIVE_MPTCP_S if mptcp else KEEP_ALIVE_S)


def main() -> None:
    """Console script entry point (`uv run app`)."""
    s = get_settings()
    sock = listening_socket(s.server.host, s.server.port, s.server.mptcp)
    uvicorn.Server(server_config(s.server.mptcp)).run(sockets=[sock])
