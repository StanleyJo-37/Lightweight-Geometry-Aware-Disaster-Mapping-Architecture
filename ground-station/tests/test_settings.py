import pytest
from pydantic import ValidationError

from app.settings import Settings


def test_defaults():
    s = Settings()
    assert str(s.storage.data_dir) == "missions"
    assert (s.server.host, s.server.port, s.server.mptcp) == ("0.0.0.0", 9000, False)
    assert (s.faults.delay_s, s.faults.fail_every) == (0.0, 0)


def test_nested_environment_variables(monkeypatch):
    monkeypatch.setenv("GS_STORAGE__DATA_DIR", "/data")
    monkeypatch.setenv("GS_SERVER__PORT", "9100")
    monkeypatch.setenv("GS_SERVER__MPTCP", "true")
    monkeypatch.setenv("GS_FAULTS__FAIL_EVERY", "3")
    s = Settings()
    assert str(s.storage.data_dir) == "/data"
    assert s.server.port == 9100 and s.server.mptcp is True
    assert s.faults.fail_every == 3


def test_old_flat_names_are_rejected(monkeypatch):
    monkeypatch.setenv("GS_DATA_DIR", "/data")
    with pytest.raises(ValidationError):
        Settings()


@pytest.mark.parametrize("env, value", [
    ("GS_SERVER__PORT", "0"), ("GS_SERVER__PORT", "70000"),
    ("GS_FAULTS__DELAY_S", "-1"), ("GS_FAULTS__FAIL_EVERY", "-2"),
])
def test_out_of_range_values_are_rejected(monkeypatch, env, value):
    monkeypatch.setenv(env, value)
    with pytest.raises(ValidationError):
        Settings()
