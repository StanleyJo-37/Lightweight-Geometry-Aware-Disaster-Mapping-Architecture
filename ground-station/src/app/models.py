"""What the drone sends: package metadata and the chunked-upload start request."""

import re
from typing import Literal

from pydantic import BaseModel, Field

Quality = Literal["high", "medium", "low"]
QUALITY_ORDER = {"low": 1, "medium": 2, "high": 3}
# Which PNGs each quality level must carry.
REQUIRED_FILES: dict[str, set[str]] = {
    "high": {"seg", "depth", "normals"},
    "medium": {"seg", "depth"},
    "low": {"seg"},
}
SAFE_ID = re.compile(r"^[A-Za-z0-9._-]+$")  # mission_id and upload_id become folder names
SHA256 = re.compile(r"^[0-9a-f]{64}$")


class Meta(BaseModel):
    mission_id: str
    frame_seq: int
    quality: Quality
    kind: Literal["quick", "upgrade"] | None = None
    captured_at: str | None = None
    sent_at: str | None = None


class StartRequest(BaseModel):
    mission_id: str
    frame_seq: int
    quality: Quality
    kind: Literal["quick", "upgrade"] | None = None
    total_bytes: int = Field(gt=0)
    sha256: str
