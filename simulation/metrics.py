#!/usr/bin/env python3
"""The paper's metrics for one or more runs (spec section 10).

    metrics.py RUN_DIR [RUN_DIR ...] [--csv summary.csv]

A run folder holds the logs of one run:

    mission.jsonl    the drone's log           (onboard: <log.dir>/<start time>/mission.jsonl)
    arrivals.jsonl   the ground station's log  (ground station: <data_dir>/<mission_id>/arrivals.jsonl)
    netem.events     the fault script's log    (optional, simulation/netem: netem-<iface>.events)

The metrics come from the ground station's arrival log, the receiver's view of
what happened. The drone log gives the start time, the number of frames
captured and the run's label (setup, fault, seed). With several folders a
`--csv` file gets one row per run. Standard library only.

Definitions
    coverage            share of captured frames with at least one package at the ground
                        station, over time since the mission started
    data lost           captured frames whose high package never arrived
    time to first report  mission start to the first package arriving
    damage report delay   capture to the frame's first package arriving (median, p95)
    recovery time       outage end to the last package that arrived afterwards for a frame
                        captured before the outage ended: the backlog draining. None
                        without an outage, or when nothing was waiting (S1 drops it)
    quality mix         share of delivered frames whose first package was high, medium, low
"""

import argparse
import csv
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

QUALITY_ORDER = {"low": 1, "medium": 2, "high": 3}
STORED_EVENTS = {"stored", "upgraded"}  # arrivals that put new data on disk

CSV_COLUMNS = [
    "run", "mission_id", "setup", "fault", "seed", "end_reason", "duration_s",
    "frames_captured", "frames_delivered", "frames_high", "frames_lost", "lost_fraction",
    "coverage_final", "time_to_first_report_s", "delay_median_s", "delay_p95_s",
    "recovery_s", "mix_high", "mix_medium", "mix_low", "level_changes", "arrival_bytes",
]


def parse_time(text: str | None) -> float | None:
    """Seconds since the epoch from 2026-12-19T10:00:17.500Z, or None."""
    if not text:
        return None
    return datetime.fromisoformat(text).timestamp()  # Python 3.11+ reads the Z


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise SystemExit(f"{path}:{n}: not JSON ({e})") from e
    return records


def percentile(values: list[float], q: float) -> float | None:
    """The q-th percentile (0-100), linear between ranks like numpy's default."""
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def rounded(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(value, digits)


def compute(drone: list[dict], arrivals: list[dict], netem: list[dict]) -> dict:
    """The metrics of one run from its three logs (lists of JSON records)."""
    start = next((r for r in drone if r["event"] == "mission_start"), None)
    end = next((r for r in drone if r["event"] == "mission_end"), None)
    run = (start or {}).get("run") or {}

    # Frames captured: when, by the drone's own clock.
    captured_at: dict[int, float] = {}
    for r in drone:
        if r["event"] == "frame_captured":
            captured_at[r["seq"]] = parse_time(r["captured_at"])
    frames_captured = len(captured_at)
    if end and end.get("frames_captured") is not None:
        frames_captured = max(frames_captured, end["frames_captured"])

    t0 = parse_time(start["ts"]) if start else None

    # What reached the ground station, per frame: the first package and the best one.
    first: dict[int, dict] = {}
    best: dict[int, str] = {}
    for a in sorted(arrivals, key=lambda a: a["arrived_at"]):
        if a["event"] not in STORED_EVENTS:
            continue
        seq = a["frame_seq"]
        first.setdefault(seq, a)
        if QUALITY_ORDER[a["quality"]] > QUALITY_ORDER.get(best.get(seq, ""), 0):
            best[seq] = a["quality"]
        if t0 is None:  # no drone log: the earliest capture stands in for the start
            t0 = parse_time(a.get("captured_at"))

    arrive_time = {seq: parse_time(a["arrived_at"]) for seq, a in first.items()}
    delivered = len(first)
    frames_high = sum(1 for q in best.values() if q == "high")
    total = max(frames_captured, delivered)

    # Damage report delay: capture to first package. The ground station's own
    # copy of captured_at is used, so the delay needs no drone log.
    delays = []
    for seq, a in first.items():
        cap = parse_time(a.get("captured_at")) or captured_at.get(seq)
        if cap is not None:
            delays.append(arrive_time[seq] - cap)

    arrivals_sorted = sorted(arrive_time.values())
    coverage_curve = [
        [rounded(t - t0, 3) if t0 is not None else None, rounded((i + 1) / total, 4)]
        for i, t in enumerate(arrivals_sorted)
    ] if total else []

    mix_counts = {q: 0 for q in QUALITY_ORDER}
    for a in first.values():
        mix_counts[a["quality"]] += 1

    # Recovery: the backlog draining after the link came back.
    outage_ends = [parse_time(e["ts"]) for e in netem if e["event"] == "outage_end"]
    recovery = None
    if outage_ends:
        link_back = max(outage_ends)
        late = [
            parse_time(a["arrived_at"])
            for a in arrivals
            if a["event"] in STORED_EVENTS
            and parse_time(a["arrived_at"]) > link_back
            and (parse_time(a.get("captured_at")) or 0) < link_back
        ]
        if late:
            recovery = max(late) - link_back

    return {
        "run": run_label(run),
        "mission_id": (start or {}).get("mission_id"),
        "setup": run.get("setup"),
        "fault": run.get("fault"),
        "seed": run.get("seed"),
        "end_reason": (end or {}).get("reason"),
        "duration_s": (end or {}).get("duration_s"),
        "frames_captured": frames_captured,
        "frames_delivered": delivered,
        "frames_high": frames_high,
        "frames_lost": total - frames_high,
        "lost_fraction": rounded((total - frames_high) / total, 4) if total else None,
        "coverage_final": rounded(delivered / total, 4) if total else None,
        "time_to_first_report_s": rounded(arrivals_sorted[0] - t0) if arrivals_sorted and t0 else None,
        "delay_median_s": rounded(statistics.median(delays)) if delays else None,
        "delay_p95_s": rounded(percentile(delays, 95)),
        "recovery_s": rounded(recovery),
        "outage_start": e_ts(netem, "outage_start"),
        "outage_end": e_ts(netem, "outage_end"),
        "mix_high": rounded(mix_counts["high"] / delivered, 4) if delivered else None,
        "mix_medium": rounded(mix_counts["medium"] / delivered, 4) if delivered else None,
        "mix_low": rounded(mix_counts["low"] / delivered, 4) if delivered else None,
        "level_changes": sum(1 for r in drone if r["event"] == "level_change"),
        "arrival_bytes": sum(a.get("bytes", 0) for a in arrivals if a["event"] in STORED_EVENTS),
        "coverage_curve": coverage_curve,
    }


def run_label(run: dict) -> str | None:
    """S3-F2-seed1 when the drone log labelled the run, else None."""
    if run.get("setup") and run.get("fault") and run.get("seed") is not None:
        return f"{run['setup']}-{run['fault']}-seed{run['seed']}"
    return None


def e_ts(netem: list[dict], event: str) -> str | None:
    return next((e["ts"] for e in reversed(netem) if e["event"] == event), None)


def load_run(folder: Path) -> dict:
    arrivals_path = folder / "arrivals.jsonl"
    if not arrivals_path.exists():
        raise SystemExit(f"{folder}: no arrivals.jsonl (the ground station's log)")
    result = compute(
        read_jsonl(folder / "mission.jsonl"),
        read_jsonl(arrivals_path),
        read_jsonl(folder / "netem.events"),
    )
    if not result["run"]:
        result["run"] = folder.name  # an unlabelled run is named by its folder
    return result


def main(argv: list[str] | None = None, quiet: bool = False) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+", type=Path, help="run folders")
    parser.add_argument("--csv", type=Path, help="one row per run, without the coverage curve")
    args = parser.parse_args(argv)

    results = [load_run(folder) for folder in args.runs]
    if args.csv:
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)
    if not quiet:
        json.dump(results[0] if len(results) == 1 else results, sys.stdout, indent=2)
        print()


if __name__ == "__main__":
    main()
