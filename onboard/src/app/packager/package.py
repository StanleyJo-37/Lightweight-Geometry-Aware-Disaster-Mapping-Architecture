"""Turn one frame's inference result into the three packages (high/medium/low)."""

from dataclasses import dataclass
from enum import StrEnum

from app.camera.types import Frame
from app.inference.base import InferenceResult
from app.packager.damage import class_shares, damage_score, shares_to_meta
from app.packager.encode import encode_depth, encode_normals, encode_seg
from app.packager.resize import downscale_depth, downscale_seg, upscale_seg
from app.utils import clock
from app.utils.classes import SemanticClass


class Quality(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass(frozen=True)
class Package:
    """One frame at one quality level, ready to send.

    `meta` holds only what the packager knows. The sender adds the rest
    (mission_id, kind, sent_at, position, sender) when it sends.
    `files` maps the multipart field name ("seg", "depth", "normals") to PNG bytes.
    """

    seq: int
    quality: Quality
    meta: dict
    files: dict[str, bytes]

    @property
    def size(self) -> int:
        return sum(len(b) for b in self.files.values())


def build_packages(
    frame: Frame,
    result: InferenceResult,
    weights: dict[SemanticClass, float],
) -> dict[Quality, Package]:
    # The summary is counted on the model's own seg map. Enlarging it later
    # repeats every pixel equally, so the shares would be the same. It is shared
    # by all three packages.
    shares = class_shares(result.seg)
    damage = {
        "score": round(damage_score(shares, weights), 6),
        "class_share": shares_to_meta(shares),
    }

    def package(quality: Quality, files: dict[str, bytes]) -> Package:
        meta = {
            "frame_seq": frame.seq,
            "quality": quality.value,
            "captured_at": clock.to_iso(frame.captured_at),
            "damage": damage,
        }
        if frame.position is not None:
            meta["position"] = frame.position
        return Package(frame.seq, quality, meta, files)

    seg_high = upscale_seg(result.seg, 8)
    seg_medium = downscale_seg(seg_high, 2)
    return {
        Quality.HIGH: package(Quality.HIGH, {
            "seg": encode_seg(seg_high),
            "depth": encode_depth(result.depth),
            "normals": encode_normals(result.normals),
        }),
        Quality.MEDIUM: package(Quality.MEDIUM, {
            "seg": encode_seg(seg_medium),
            "depth": encode_depth(downscale_depth(result.depth, 2)),
        }),
        Quality.LOW: package(Quality.LOW, {
            "seg": encode_seg(downscale_seg(seg_medium, 2)),
        }),
    }
