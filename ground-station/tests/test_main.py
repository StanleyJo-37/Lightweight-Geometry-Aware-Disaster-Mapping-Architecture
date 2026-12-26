import socket

import pytest

from app.main import IPPROTO_MPTCP, listening_socket, server_config


def test_listening_socket_is_plain_tcp_by_default():
    sock = listening_socket("127.0.0.1", 0, mptcp=False)
    assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_PROTOCOL) == socket.IPPROTO_TCP
    sock.close()


def test_listening_socket_can_be_mptcp():
    try:
        sock = listening_socket("127.0.0.1", 0, mptcp=True)
    except OSError:
        pytest.skip("kernel has no MPTCP")
    assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_PROTOCOL) == IPPROTO_MPTCP
    sock.close()


def test_an_mptcp_connection_outlives_a_change_of_path():
    assert server_config(mptcp=True).timeout_keep_alive > 30
    assert server_config(mptcp=False).timeout_keep_alive == 5  # uvicorn's default
