import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class SharedBaseConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StorageConfig(SharedBaseConfig):
    data_dir: Path = Path("missions")  # received packages, arrival logs, partial uploads


class ServerConfig(SharedBaseConfig):
    # Where `uv run app` listens. The drone's default uplink URL is port 9000.
    host: str = "0.0.0.0"
    port: int = Field(default=9000, ge=1, le=65535)
    # Listen with Multipath TCP (Linux), so the drone's MPTCP client can use
    # several paths. A plain TCP client still connects.
    mptcp: bool = False


class FaultConfig(SharedBaseConfig):
    """Fault injection for tests, applied to every uplink request."""

    delay_s: float = Field(default=0.0, ge=0)  # sleep before handling a request ...
    fail_every: int = Field(default=0, ge=0)  # ... answer every Nth with a 503 (0 = never)


# The variable names before the settings were grouped, and what replaced them.
# The environment source ignores names it does not know, so a stale GS_DATA_DIR
# would silently be dropped and the default used: refuse it instead.
_RENAMED = {
    "GS_DATA_DIR": "GS_STORAGE__DATA_DIR",
    "GS_HOST": "GS_SERVER__HOST",
    "GS_PORT": "GS_SERVER__PORT",
    "GS_MPTCP": "GS_SERVER__MPTCP",
    "GS_DELAY_S": "GS_FAULTS__DELAY_S",
    "GS_FAIL_EVERY": "GS_FAULTS__FAIL_EVERY",
}


class Settings(BaseSettings):
    """Environment variables, nested with `__`: GS_STORAGE__DATA_DIR,
    GS_SERVER__HOST, GS_SERVER__PORT, GS_SERVER__MPTCP, GS_FAULTS__DELAY_S,
    GS_FAULTS__FAIL_EVERY."""

    model_config = SettingsConfigDict(
        env_prefix="GS_", env_nested_delimiter="__", extra="forbid"
    )

    storage: StorageConfig = StorageConfig()
    server: ServerConfig = ServerConfig()
    faults: FaultConfig = FaultConfig()

    @model_validator(mode="before")
    @classmethod
    def _reject_renamed_variables(cls, data):
        stale = {old: new for old, new in _RENAMED.items() if old in os.environ}
        if stale:
            listing = ", ".join(f"{old} is now {new}" for old, new in stale.items())
            raise ValueError(f"renamed environment variables: {listing}")
        return data


@lru_cache
def get_settings() -> Settings:
    return Settings()
