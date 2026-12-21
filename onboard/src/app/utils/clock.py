import time
from datetime import UTC, datetime


def now() -> datetime:
    """UTC wall time, for timestamps in meta and logs."""
    return datetime.now(UTC)

def monotonic() -> float:
    """Seconds from a counter that only moves forward, for durations."""
    return time.monotonic()

def to_iso(dt: datetime) -> str:
    """Format as the uplink contract does: 2026-12-19T10:00:17.500Z"""
    return dt.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
