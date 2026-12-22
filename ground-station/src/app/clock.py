from datetime import UTC, datetime


def now_iso() -> str:
    """UTC wall time as the uplink contract writes it: 2026-12-19T10:00:17.500Z"""
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
