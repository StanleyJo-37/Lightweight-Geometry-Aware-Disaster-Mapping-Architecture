from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Env vars: GS_DATA_DIR, GS_DELAY_S, GS_FAIL_EVERY."""

    model_config = SettingsConfigDict(env_prefix="GS_", extra="forbid")

    data_dir: Path = Path("missions")
    # Fault injection for tests: sleep before handling each request ...
    delay_s: float = 0.0
    # ... and answer every Nth request with a 503 without storing anything (0 = never).
    fail_every: int = 0


@lru_cache
def get_settings() -> Settings:
    return Settings()
