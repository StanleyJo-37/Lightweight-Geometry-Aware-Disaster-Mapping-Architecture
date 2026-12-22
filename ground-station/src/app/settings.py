from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Env vars: GS_DATA_DIR, GS_DELAY_S, GS_FAIL_EVERY, GS_HOST, GS_PORT, GS_MPTCP."""

    model_config = SettingsConfigDict(env_prefix="GS_", extra="forbid")

    data_dir: Path = Path("missions")
    # Fault injection for tests: sleep before handling each request ...
    delay_s: float = 0.0
    # ... and answer every Nth request with a 503 without storing anything (0 = never).
    fail_every: int = 0
    # Where `uv run app` listens. The drone's default uplink URL is port 9000.
    host: str = "0.0.0.0"
    port: int = 9000
    # Listen with Multipath TCP (Linux), so the drone's MPTCP client can use
    # several paths. A plain TCP client still connects.
    mptcp: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
