"""Fault injection for tests: a delay and periodic 503s on every uplink request."""

import asyncio
from itertools import count
from typing import Annotated

from fastapi import Depends, HTTPException, Request

from .clock import now_iso
from .settings import FaultConfig, Settings, get_settings


class FaultInjector:
    """Counts requests, so "every Nth" is per app, not per process."""

    def __init__(self) -> None:
        self._requests = count(1)

    async def apply(self, cfg: FaultConfig) -> None:
        if cfg.delay_s:
            await asyncio.sleep(cfg.delay_s)
        if cfg.fail_every and next(self._requests) % cfg.fail_every == 0:
            raise HTTPException(503, "injected failure")


def arrival_time() -> str:
    """When the request reached the server: taken before any injected delay.
    FastAPI calls this once per request however many places depend on it."""
    return now_iso()


async def inject_faults(
    request: Request,
    _arrived_at: Annotated[str, Depends(arrival_time)],  # so the stamp comes before the delay
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    await request.app.state.faults.apply(settings.faults)
