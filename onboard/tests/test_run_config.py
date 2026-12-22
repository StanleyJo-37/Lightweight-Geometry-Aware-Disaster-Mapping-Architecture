import pytest
from pydantic import ValidationError

from app.config import SETUPS, RunConfig, Settings


def sender_for(setup: str) -> dict:
    return {k: {"enabled": v} for k, v in SETUPS[setup].items()}


@pytest.mark.parametrize("setup", list(SETUPS))
def test_each_setup_accepts_its_own_mechanisms(setup):
    s = Settings(run={"setup": setup, "fault": "F1", "seed": 1}, sender=sender_for(setup))
    assert s.run.name == f"{setup}-F1-seed1"


def test_a_setup_that_disagrees_with_the_mechanisms_is_refused():
    with pytest.raises(ValidationError, match="adaptive_quality.enabled=True"):
        Settings(run={"setup": "S3"}, sender=sender_for("S2"))
    with pytest.raises(ValidationError, match="multipath_tcp.enabled=False"):
        Settings(run={"setup": "S4"}, sender=sender_for("S5"))


def test_no_setup_means_no_check():
    Settings(sender={"damage_first": {"enabled": True}})  # any mix is fine unlabelled


def test_name_needs_all_three_parts_and_a_seed_of_zero_counts():
    assert RunConfig(setup="S1", fault="F4").name is None
    assert RunConfig(setup="S1", fault="F4", seed=0).name == "S1-F4-seed0"


def test_environment_variables(monkeypatch):
    monkeypatch.setenv("DRONE_RUN__SETUP", "S2")
    monkeypatch.setenv("DRONE_RUN__FAULT", "F3")
    monkeypatch.setenv("DRONE_RUN__SEED", "2")
    monkeypatch.setenv("DRONE_SENDER__STORE_AND_FORWARD__ENABLED", "true")
    assert Settings().run.name == "S2-F3-seed2"
