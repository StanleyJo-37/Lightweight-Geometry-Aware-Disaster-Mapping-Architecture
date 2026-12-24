import csv
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import metrics

T0 = datetime(2026, 12, 22, 10, 0, 0, tzinfo=UTC)


def iso(sec: float) -> str:
    return (T0 + timedelta(seconds=sec)).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def drone(frames: int, run=None, level_changes=0, reason="completed", fps=2):
    out = [{"ts": iso(0), "event": "mission_start", "mission_id": "m", "run": run or {}, "config": {}}]
    out += [
        {"ts": iso(i / fps), "event": "frame_captured", "seq": i, "captured_at": iso(i / fps)}
        for i in range(frames)
    ]
    out += [{"ts": iso(5), "event": "level_change"}] * level_changes
    out.append({"ts": iso(30), "event": "mission_end", "frames_captured": frames,
                "duration_s": 30.0, "reason": reason})
    return out


def arrival(seq, quality, at, event="stored", fps=2, size=100):
    return {"arrived_at": iso(at), "event": event, "frame_seq": seq, "quality": quality,
            "kind": "quick", "bytes": size, "captured_at": iso(seq / fps), "sent_at": None}


def test_a_clean_run():
    arrivals = [arrival(i, "high", i / 2 + 0.4) for i in range(4)]  # 0.4 s after capture
    r = metrics.compute(drone(4, run={"setup": "S1", "fault": "F1", "seed": 1}), arrivals, [])
    assert r["run"] == "S1-F1-seed1" and r["mission_id"] == "m"
    assert (r["frames_captured"], r["frames_delivered"], r["frames_high"]) == (4, 4, 4)
    assert r["frames_lost"] == 0 and r["lost_fraction"] == 0 and r["coverage_final"] == 1.0
    assert r["time_to_first_report_s"] == 0.4
    assert r["delay_median_s"] == 0.4 and r["delay_p95_s"] == 0.4
    assert (r["mix_high"], r["mix_medium"], r["mix_low"]) == (1.0, 0.0, 0.0)
    assert r["recovery_s"] is None
    assert r["arrival_bytes"] == 400


def test_lost_frames_are_those_whose_high_package_never_arrived():
    arrivals = [
        arrival(0, "high", 0.4),
        arrival(1, "low", 1.0), arrival(1, "high", 9.0, event="upgraded"),   # upgraded later
        arrival(2, "low", 1.5),                                               # never upgraded
        # frame 3 never arrived at all
    ]
    r = metrics.compute(drone(4), arrivals, [])
    assert r["frames_delivered"] == 3 and r["frames_high"] == 2
    assert r["frames_lost"] == 2 and r["lost_fraction"] == 0.5
    assert r["coverage_final"] == 0.75


def test_quality_mix_counts_the_first_package_of_each_frame():
    arrivals = [
        arrival(0, "low", 1.0), arrival(0, "high", 8.0, event="upgraded"),
        arrival(1, "medium", 1.4),
        arrival(2, "high", 1.8),
        arrival(3, "low", 2.2),
    ]
    r = metrics.compute(drone(4), arrivals, [])
    assert (r["mix_high"], r["mix_medium"], r["mix_low"]) == (0.25, 0.25, 0.5)


def test_duplicates_and_ignored_arrivals_do_not_count_as_first():
    arrivals = [
        arrival(0, "high", 5.0),
        arrival(0, "high", 2.0, event="duplicate"),   # earlier in time but stores nothing
        arrival(0, "low", 3.0, event="ignored"),
    ]
    r = metrics.compute(drone(1), arrivals, [])
    assert r["time_to_first_report_s"] == 5.0
    assert r["arrival_bytes"] == 100


def test_delay_percentiles():
    # delays 1..20 s after capture
    arrivals = [arrival(i, "high", i / 2 + (i + 1)) for i in range(20)]
    r = metrics.compute(drone(20), arrivals, [])
    assert r["delay_median_s"] == 10.5
    assert r["delay_p95_s"] == pytest.approx(19.05)


def test_coverage_curve_rises_with_first_arrivals():
    arrivals = [arrival(0, "high", 1), arrival(1, "high", 2), arrival(1, "high", 3, event="duplicate")]
    r = metrics.compute(drone(4), arrivals, [])
    assert r["coverage_curve"] == [[1.0, 0.25], [2.0, 0.5]]


def test_recovery_is_the_backlog_draining_after_the_link_returns():
    netem = [
        {"ts": iso(10), "event": "outage_start"},
        {"ts": iso(20), "event": "outage_end"},
    ]
    arrivals = [
        arrival(0, "high", 0.5),                       # before the outage
        arrival(24, "high", 23.0, fps=1) | {"captured_at": iso(12)},   # captured in the outage
        arrival(25, "high", 27.5, fps=1) | {"captured_at": iso(14)},   # the last of the backlog
        arrival(40, "high", 41.0, fps=1) | {"captured_at": iso(40)},   # captured after: not backlog
    ]
    r = metrics.compute(drone(4), arrivals, netem)
    assert r["recovery_s"] == 7.5
    assert r["outage_start"] == iso(10) and r["outage_end"] == iso(20)


def test_recovery_is_none_when_nothing_was_waiting():
    netem = [{"ts": iso(10), "event": "outage_start"}, {"ts": iso(20), "event": "outage_end"}]
    r = metrics.compute(drone(2), [arrival(0, "high", 0.5)], netem)
    assert r["recovery_s"] is None


def test_a_run_with_no_arrivals():
    r = metrics.compute(drone(3), [], [])
    assert r["frames_delivered"] == 0 and r["coverage_final"] == 0.0
    assert r["time_to_first_report_s"] is None and r["delay_median_s"] is None
    assert r["frames_lost"] == 3 and r["mix_high"] is None


def test_without_a_drone_log_the_ground_station_log_is_enough():
    r = metrics.compute([], [arrival(0, "high", 1.0), arrival(1, "high", 2.0)], [])
    assert r["frames_delivered"] == 2 and r["delay_median_s"] == 1.25
    assert r["run"] is None


def write(path: Path, records):
    path.write_text("".join(json.dumps(x) + "\n" for x in records))


def test_cli_one_json_result_and_a_csv_row_per_run(tmp_path, capsys):
    for name, setup in [("a", "S1"), ("b", "S2")]:
        folder = tmp_path / name
        folder.mkdir()
        write(folder / "mission.jsonl", drone(2, run={"setup": setup, "fault": "F2", "seed": 1}))
        write(folder / "arrivals.jsonl", [arrival(0, "high", 1.0), arrival(1, "high", 2.0)])
    out = tmp_path / "summary.csv"
    metrics.main([str(tmp_path / "a"), str(tmp_path / "b"), "--csv", str(out)])
    results = json.loads(capsys.readouterr().out)
    assert [r["run"] for r in results] == ["S1-F2-seed1", "S2-F2-seed1"]
    rows = list(csv.DictReader(out.open()))
    assert [r["setup"] for r in rows] == ["S1", "S2"]
    assert "coverage_curve" not in rows[0] and rows[0]["frames_delivered"] == "2"


def test_cli_names_an_unlabelled_run_by_its_folder(tmp_path, capsys):
    folder = tmp_path / "my-run"
    folder.mkdir()
    write(folder / "arrivals.jsonl", [arrival(0, "high", 1.0)])
    metrics.main([str(folder)])
    assert json.loads(capsys.readouterr().out)["run"] == "my-run"


def test_cli_without_an_arrivals_log_says_so(tmp_path):
    with pytest.raises(SystemExit, match="no arrivals.jsonl"):
        metrics.main([str(tmp_path)])


def test_the_delay_of_the_most_damaged_frames():
    scores = {0: 0.1, 1: 0.2, 2: 0.9, 3: 0.0, 4: 0.3}
    arrivals = [arrival(i, "high", i / 2 + (0.5 if i == 2 else 3.0)) for i in range(5)]
    r = metrics.compute(drone(5), arrivals, [], scores)
    assert (r["top20_frames"], r["top20_delivered"]) == (1, 1)
    assert r["top20_delay_median_s"] == 0.5 and r["rest_delay_median_s"] == 3.0
    # An undelivered frame still counts as one of the top 20%.
    r = metrics.compute(drone(5), [a for a in arrivals if a["frame_seq"] != 2], [], scores)
    assert (r["top20_frames"], r["top20_delivered"], r["top20_delay_median_s"]) == (1, 0, None)


def test_no_top_20_when_a_score_is_missing():
    r = metrics.compute(drone(2), [arrival(0, "high", 1.0)], [], {0: 0.5})
    assert r["top20_frames"] is None and r["rest_delay_median_s"] is None
    assert r["delay_median_s"] == 1.0 and r["high_fraction"] == 0.5


def test_arrivals_after_the_cutoff_do_not_count():
    # The last of 4 frames is captured at 1.5 s, so the cutoff is at 61.5 s.
    log = [r for r in drone(4) if r["event"] != "mission_end"]  # killed, as S1 is
    r = metrics.compute(log, [arrival(0, "high", 61.4), arrival(1, "high", 61.6)], [])
    assert r["frames_delivered"] == 1 and r["arrival_bytes"] == 100
    assert r["end_reason"] == "cutoff"
