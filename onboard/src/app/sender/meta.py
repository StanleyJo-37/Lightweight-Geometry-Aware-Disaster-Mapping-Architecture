from app.packager.package import Package
from app.utils import clock


def build_meta(package: Package, mission_id: str, kind: str) -> dict:
    return {
        "mission_id": mission_id,
        **package.meta,
        "kind": kind,
        "sent_at": clock.to_iso(clock.now()),
        # TODO the sender block (queue state, links). `position` is already in package.meta.
    }
