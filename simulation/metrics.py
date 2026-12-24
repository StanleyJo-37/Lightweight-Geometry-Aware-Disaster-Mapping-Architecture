#!/usr/bin/env python3
"""The paper's metrics for one or more runs (spec section 10).

    metrics.py RUN_DIR [RUN_DIR ...] [--csv summary.csv] [--scores RUN_DIR]

A run folder holds the logs of one run:

    mission.jsonl    the drone's log           (onboard: <log.dir>/<start time>/mission.jsonl)
    arrivals.jsonl   the ground station's log  (ground station: <data_dir>/<mission_id>/arrivals.jsonl)
    netem.events     the fault script's log    (optional, simulation/netem: netem-<iface>.events)

The metrics come from the ground station's arrival log, the receiver's view of
what happened. The drone log gives the start time, the number of frames
captured and the run's label (setup, fault, seed). With several folders a
`--csv` file gets one row per run. Standard library only.

Every setup gets the same sending time: arrivals later than CUTOFF_S after the drone
packaged its last frame are not counted. S2 to S5 stop sending there by themselves
(drain_timeout_s), S1 does not. A run with no end of its own has end_reason "cutoff".

Definitions
    coverage            share of captured frames with at least one package at the ground
                        station, over time since the mission started
    full quality        share of captured frames whose high package arrived. `lost` is the
                        rest, so it includes frames that did arrive at medium or low
    time to first report  mission start to the first package arriving
    damage report delay   capture to the frame's first package arriving (median, p95)
    top 20%             the same delay, over the 20% of captured frames with the highest damage
                        score that arrived, and how many did. Needs every frame's score:
                        from the run's own logs, or with --scores from another run of the
                        same recording (the scores are the same). None if any is missing
    recovery time       outage end to the last package that arrived afterwards for a frame
                        captured before the outage ended: the backlog draining. None
                        without an outage, or when nothing was waiting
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
CUTOFF_S = 60  # the drone app's drain_timeout_s
TOP_SHARE = 0.2  # "most damaged" frames
STORED_EVENTS = {"stored", "upgraded"}  # arrivals that put new data on disk

CSV_COLUMNS = [
    "run", "mission_id", "setup", "fault", "seed", "end_reason", "duration_s",
    "frames_captured", "frames_delivered", "frames_high", "frames_lost", "lost_fraction", "high_fraction",
    "coverage_final", "time_to_first_report_s", "delay_median_s", "delay_p95_s",
    "top20_frames", "top20_delivered", "top20_delay_median_s", "rest_delay_median_s",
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


def compute(
    drone: list[dict], arrivals: list[dict], netem: list[dict],
    scores: dict[int, float] | None = None,
) -> dict:
    """The metrics of one run from its three logs (lists of JSON records), and
    the frames' damage scores for the top 20% delay."""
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

    # The same sending time for every setup (see the top of this file).
    packaged = [parse_time(r["ts"]) for r in drone if r["event"] == "packaged"]
    if last := max(packaged or captured_at.values(), default=None):
        arrivals = [a for a in arrivals if parse_time(a["arrived_at"]) <= last + CUTOFF_S]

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
    delays: dict[int, float] = {}
    for seq, a in first.items():
        cap = parse_time(a.get("captured_at")) or captured_at.get(seq)
        if cap is not None:
            delays[seq] = arrive_time[seq] - cap

    # The same, split by damage. Ties go to the oldest frame, as in the sender.
    top: set[int] = set()
    if captured_at and scores and captured_at.keys() <= scores.keys():
        ranked = sorted(captured_at, key=lambda seq: (-scores[seq], seq))
        top = set(ranked[:max(1, round(len(ranked) * TOP_SHARE))])
    top_delays = [d for seq, d in delays.items() if seq in top]
    rest_delays = [d for seq, d in delays.items() if seq not in top]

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
        "end_reason": end.get("reason") if end else "cutoff",
        "duration_s": (end or {}).get("duration_s"),
        "frames_captured": frames_captured,
        "frames_delivered": delivered,
        "frames_high": frames_high,
        "frames_lost": total - frames_high,
        "lost_fraction": rounded((total - frames_high) / total, 4) if total else None,
        "high_fraction": rounded(frames_high / total, 4) if total else None,
        "coverage_final": rounded(delivered / total, 4) if total else None,
        "time_to_first_report_s": rounded(arrivals_sorted[0] - t0) if arrivals_sorted and t0 else None,
        "delay_median_s": rounded(statistics.median(delays.values())) if delays else None,
        "delay_p95_s": rounded(percentile(list(delays.values()), 95)),
        "top20_frames": len(top) or None,
        "top20_delivered": len(top & first.keys()) if top else None,
        "top20_delay_median_s": rounded(statistics.median(top_delays)) if top_delays else None,
        "rest_delay_median_s": rounded(statistics.median(rest_delays)) if top and rest_delays else None,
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


def load_scores(folder: Path) -> dict[int, float]:
    """Damage score per frame: from the drone's log, else (older logs) from the
    packages at the ground station, which only has the frames that arrived."""
    scores = {
        r["seq"]: r["damage_score"]
        for r in read_jsonl(folder / "mission.jsonl")
        if r["event"] == "packaged" and "damage_score" in r
    }
    if not scores:
        for path in folder.glob("gs/*/*/meta.json"):
            meta = json.loads(path.read_text())
            scores[meta["frame_seq"]] = meta["damage"]["score"]
    return scores


def load_run(folder: Path, scores: dict[int, float] | None = None) -> dict:
    arrivals_path = folder / "arrivals.jsonl"
    if not arrivals_path.exists():
        raise SystemExit(f"{folder}: no arrivals.jsonl (the ground station's log)")
    result = compute(
        read_jsonl(folder / "mission.jsonl"),
        read_jsonl(arrivals_path),
        read_jsonl(folder / "netem.events"),
        scores or load_scores(folder),
    )
    if not result["run"]:
        result["run"] = folder.name  # an unlabelled run is named by its folder
    return result


def main(argv: list[str] | None = None, quiet: bool = False) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+", type=Path, help="run folders")
    parser.add_argument("--csv", type=Path, help="one row per run, without the coverage curve")
    parser.add_argument("--scores", type=Path, metavar="RUN_DIR",
                        help="take the damage scores from this run (same recording and model, all frames delivered)")
    args = parser.parse_args(argv)

    scores = load_scores(args.scores) if args.scores else None
    results = [load_run(folder, scores) for folder in args.runs]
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
