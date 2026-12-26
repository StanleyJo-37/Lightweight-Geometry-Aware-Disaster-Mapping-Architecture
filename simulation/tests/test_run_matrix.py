import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_matrix as rm

DRONE_IP = """\
2: eth0    inet 172.28.3.20/24 brd 172.28.3.255 scope global eth0
3: eth1    inet 172.28.1.20/24 brd 172.28.1.255 scope global eth1
4: eth2    inet 172.28.2.20/24 brd 172.28.2.255 scope global eth2
"""
GS_IP = """\
2: eth0    inet 172.28.1.10/24 brd 172.28.1.255 scope global eth0
3: eth1    inet 172.28.2.10/24 brd 172.28.2.255 scope global eth1
"""


class FakeShell:
    """Answers like the containers would, and writes the logs they would write."""

    dry_run = False

    def __init__(self, fail_when: str | None = None, topics_after: int = 0):
        self.calls: list[tuple[list[str], dict | None]] = []
        self.fail_when = fail_when
        self.topics_after = topics_after
        self.topic_calls = 0

    def text(self) -> list[str]:
        return [" ".join(a) for a, _ in self.calls]

    def run(self, args, env=None, check=True):
        self.calls.append((args, env))
        line = " ".join(args)
        if self.fail_when and self.fail_when in line:
            if check:
                raise RuntimeError(f"{line} failed")
            return ""
        if "gz topic -l" in line:
            self.topic_calls += 1
            return "/world/baylands/x/camera/image\n" if self.topic_calls > self.topics_after else ""
        if "ip -o -4 addr show" in line:
            return DRONE_IP if "drone-app" in line else GS_IP
        if "inspect" in line:
            return "0\n"
        if "stop" in args and "-t" in args and "drone-app" in args:
            self.write_logs(env)
        return ""

    def write_logs(self, env):
        folder = Path(env["RUN_DIR"])
        labels = dict(x.split("=", 1) for x in Path(env["DRONE_ENV_FILE"]).read_text().split())
        mid = f"{labels['DRONE_RUN__SETUP']}-{labels['DRONE_RUN__FAULT']}-seed{labels['DRONE_RUN__SEED']}-t"
        run = {"setup": labels["DRONE_RUN__SETUP"], "fault": labels["DRONE_RUN__FAULT"],
               "seed": int(labels["DRONE_RUN__SEED"])}
        (folder / "drone" / "20261222T100000Z").mkdir(parents=True)
        records = [
            {"ts": "2026-12-22T10:00:00.000Z", "event": "mission_start", "mission_id": mid, "run": run},
            {"ts": "2026-12-22T10:00:01.000Z", "event": "frame_captured", "seq": 0,
             "captured_at": "2026-12-22T10:00:01.000Z"},
            {"ts": "2026-12-22T10:00:09.000Z", "event": "mission_end", "frames_captured": 1,
             "duration_s": 9.0, "reason": "completed"},
        ]
        (folder / "drone" / "20261222T100000Z" / "mission.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in records))
        (folder / "gs" / mid).mkdir(parents=True)
        (folder / "gs" / mid / "arrivals.jsonl").write_text(json.dumps({
            "arrived_at": "2026-12-22T10:00:02.000Z", "event": "stored", "frame_seq": 0,
            "quality": "high", "kind": "quick", "bytes": 10,
            "captured_at": "2026-12-22T10:00:01.000Z", "sent_at": None}) + "\n")
        (folder / "netem" / "netem-eth1.events").write_text(
            '{"ts":"2026-12-22T10:00:00.500Z","event":"fault_applied","iface":"eth1"}\n')


def make(tmp_path, shell=None, **kw):
    shell = shell or FakeShell()
    return shell, rm.MatrixRunner(shell, tmp_path / "runs", sleep=lambda s: None, **kw)


def test_the_setup_table_matches_the_drone_apps():
    pytest.importorskip("app.config")
    from app.config import SETUPS

    assert rm.SETUPS == SETUPS


def test_drone_env_has_the_labels_and_the_setups_switches():
    env = dict(line.split("=") for line in rm.drone_env("S3", "F2", 1).split())
    assert env["DRONE_RUN__SETUP"] == "S3" and env["DRONE_RUN__FAULT"] == "F2"
    assert env["DRONE_RUN__SEED"] == "1"
    assert env["DRONE_SENDER__STORE_AND_FORWARD__ENABLED"] == "true"
    assert env["DRONE_SENDER__ADAPTIVE_QUALITY__ENABLED"] == "true"
    assert env["DRONE_SENDER__DAMAGE_FIRST__ENABLED"] == "false"
    assert env["DRONE_SENDER__MULTIPATH_TCP__ENABLED"] == "false"
    assert "DRONE_SENDER__MULTIPATH_TCP__BACKUP_HOST" not in env
    assert "DRONE_SENDER__MULTIPATH_TCP__BACKUP_HOST=172.28.2.10\n" in rm.drone_env("S5", "F4", 1)


def test_interface_for_finds_the_name_by_address():
    assert rm.interface_for(DRONE_IP, "172.28.1.20") == "eth1"
    assert rm.interface_for("5: eth3@if9    inet 10.0.0.2/24 scope global eth3", "10.0.0.2") == "eth3"
    with pytest.raises(RuntimeError, match="172.28.9.9"):
        rm.interface_for(DRONE_IP, "172.28.9.9")


def test_one_run_in_order(tmp_path):
    shell, runner = make(tmp_path)
    info = runner.run_one("S3", "F2", 2)
    assert info["status"] == "ok" and info["drone_exit_code"] == 0
    calls = shell.text()

    def at(fragment):
        return next(i for i, c in enumerate(calls) if fragment in c)

    assert (at("up -d --force-recreate --no-deps ground-station") < at("python3 -c")
            < at("up -d --force-recreate --no-deps drone-app") < at("/netem/apply_fault.sh")
            < at("stop -t 90 drone-app") < at("stop ground-station"))
    fault_call = next(c for c in calls if "apply_fault.sh" in c)
    assert fault_call.endswith("apply_fault.sh F2 eth1 2")  # the wifi interface, found by address
    assert not any("mptcp" in c for c in calls)

    folder = tmp_path / "runs" / "S3-F2-seed2"
    assert (folder / "drone.env").read_text() == rm.drone_env("S3", "F2", 2)
    for name in ("mission.jsonl", "arrivals.jsonl", "netem.events", "metrics.json", "run.json"):
        assert (folder / name).exists(), name
    result = json.loads((folder / "metrics.json").read_text())
    assert result["run"] == "S3-F2-seed2" and result["frames_high"] == 1
    assert json.loads((folder / "run.json").read_text())["status"] == "ok"


def test_the_compose_environment_of_a_run(tmp_path):
    shell, runner = make(tmp_path)
    runner.run_one("S5", "F1", 1)
    env = shell.calls[0][1]
    folder = str(tmp_path / "runs" / "S5-F1-seed1")
    assert env["RUN_DIR"] == folder and env["DRONE_ENV_FILE"] == folder + "/drone.env"
    assert env["GS_MPTCP"] == "true" and env["DRONE_START_DELAY_S"] == "8"
    assert shell.calls[0][0][:3] == ["docker", "compose", "-f"]


def test_the_f4_outage_is_centred_in_the_run(tmp_path):
    shell, runner = make(tmp_path, duration_s=120, start_delay_s=8)
    runner.run_one("S1", "F4", 1)
    args, _ = next(c for c in shell.calls if "apply_fault.sh" in " ".join(c[0]))
    assert "F4_AFTER_S=53" in args and "F4_DURATION_S=30" in args  # 8 + 60 - 15 -> ends at 83 of 128
    assert "NETEM_STATE_DIR=/netem-state" in args


def test_s5_adds_the_second_path(tmp_path):
    shell, runner = make(tmp_path)
    runner.run_one("S5", "F2", 1)
    calls = shell.text()
    assert any(c.endswith("ground-station ip mptcp endpoint add 172.28.2.10 dev eth1 signal") for c in calls)
    assert any(c.endswith("drone-app ip mptcp endpoint add 172.28.2.20 dev eth2 subflow") for c in calls)
    assert any("drone-app ip mptcp limits set subflow 2 add_addr_accepted 2" in c for c in calls)


def test_a_failed_run_is_recorded_and_the_matrix_goes_on(tmp_path):
    shell, runner = make(tmp_path, shell=FakeShell(fail_when="apply_fault.sh F3"))
    results = runner.run_matrix(["S1"], ["F3", "F1"], [1])
    assert [r["status"] for r in results] == ["failed", "ok"]
    assert "apply_fault.sh F3" in results[0]["error"]
    failed = json.loads((tmp_path / "runs" / "S1-F3-seed1" / "run.json").read_text())
    assert failed["status"] == "failed"
    assert not (tmp_path / "runs" / "S1-F3-seed1" / "metrics.json").exists()
    assert any("stop drone-app ground-station" in c for c in shell.text())  # cleaned up


def test_finished_runs_are_skipped_unless_forced(tmp_path):
    shell, runner = make(tmp_path)
    assert len(runner.run_matrix(["S1"], ["F1"], [1, 2])) == 2
    n = len(shell.calls)
    assert runner.run_matrix(["S1"], ["F1"], [1, 2]) == []
    assert len(shell.calls) == n
    assert len(runner.run_matrix(["S1"], ["F1"], [1], force=True)) == 1


def test_a_run_with_no_logs_fails_with_a_clear_message(tmp_path):
    class Silent(FakeShell):
        def write_logs(self, env):
            pass

    _, runner = make(tmp_path, shell=Silent())
    info = runner.run_one("S1", "F1", 1)
    assert info["status"] == "failed" and "no mission.jsonl" in info["error"]


def test_summary_has_one_row_per_run(tmp_path):
    _, runner = make(tmp_path)
    runner.run_matrix(["S1", "S2"], ["F1"], [1])
    summary = runner.write_summary()
    rows = list(csv.DictReader(summary.open()))
    assert [r["run"] for r in rows] == ["S1-F1-seed1", "S2-F1-seed1"]


def test_start_sim_waits_for_the_camera_topic(tmp_path):
    shell, runner = make(tmp_path, shell=FakeShell(topics_after=2))
    runner.start_sim()
    assert shell.topic_calls == 3


def test_main_exit_status_and_validation(tmp_path, capsys):
    ok = rm.main(["--out", str(tmp_path), "--skip-sim", "--setups", "S1", "--faults", "F1", "--seeds", "1"],
                 shell=FakeShell(), sleep=lambda s: None)
    assert ok == 0 and "1 runs ok, 0 failed" in capsys.readouterr().out
    bad = rm.main(["--out", str(tmp_path / "b"), "--skip-sim", "--setups", "S1", "--faults", "F2", "--seeds", "1"],
                  shell=FakeShell(fail_when="apply_fault.sh"), sleep=lambda s: None)
    assert bad == 1
    for argv in (["--duration", "40"], ["--setups", "S9"], ["--seeds", "7"]):
        with pytest.raises(SystemExit):
            rm.main([*argv, "--skip-sim"], shell=FakeShell(), sleep=lambda s: None)


def test_dry_run_prints_the_commands_and_writes_nothing(tmp_path, capsys):
    out = tmp_path / "runs"
    assert rm.main(["--out", str(out), "--dry-run", "--setups", "S5", "--faults", "F4", "--seeds", "1"]) == 0
    text = capsys.readouterr().out
    assert "docker compose" in text and "apply_fault.sh F4" in text and "mptcp endpoint add" in text
    assert not out.exists()


def test_a_recording_is_replayed_whole_and_without_the_sim(tmp_path, monkeypatch):
    (tmp_path / "flight").mkdir()
    (tmp_path / "flight" / "index.jsonl").write_text('{"offset_s": 0.0}\n{"offset_s": 99.5}\n')
    monkeypatch.setattr(rm, "RECORDINGS", tmp_path)
    shell = FakeShell()
    argv = ["--recording", "flight", "--out", str(tmp_path / "runs"), "--setups", "S1", "--faults", "F1", "--seeds", "1"]
    assert rm.main(argv, shell=shell, sleep=lambda s: None) == 0
    assert not any("up -d px4-gazebo" in t for t in shell.text())
    ups = [(a, e) for a, e in shell.calls if "up" in a]
    assert ups and all(e["RECORDING"] == "flight" for _, e in ups)
    info = json.loads((tmp_path / "runs" / "S1-F1-seed1" / "run.json").read_text())
    assert info["duration_s"] == 100 + rm.REPLAY_MARGIN_S and info["recording"] == "flight"


def test_a_missing_recording_or_a_short_duration_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(rm, "RECORDINGS", tmp_path)
    with pytest.raises(SystemExit):
        rm.main(["--recording", "nope"], shell=FakeShell())
    (tmp_path / "flight").mkdir()
    (tmp_path / "flight" / "index.jsonl").write_text('{"offset_s": 99.5}\n')
    with pytest.raises(SystemExit):
        rm.main(["--recording", "flight", "--duration", "60"], shell=FakeShell())


def test_a_run_where_nothing_arrived_is_a_result_not_a_failure(tmp_path):
    class NothingArrives(FakeShell):
        def write_logs(self, env):
            super().write_logs(env)
            for log in Path(env["RUN_DIR"]).glob("gs/*/arrivals.jsonl"):
                log.unlink()

    _, runner = make(tmp_path, NothingArrives())
    assert runner.run_one("S1", "F3", 1)["status"] == "ok"
    result = json.loads((tmp_path / "runs" / "S1-F3-seed1" / "metrics.json").read_text())
    assert result["frames_captured"] == 1 and result["frames_delivered"] == 0


def test_a_killed_drone_app_is_not_ok_but_keeps_its_metrics(tmp_path):
    class Killed(FakeShell):
        def run(self, args, env=None, check=True):
            out = super().run(args, env, check)
            return "137\n" if "inspect" in args else out

    _, runner = make(tmp_path, Killed())
    assert runner.run_one("S1", "F2", 1)["status"] == "killed"
    assert (tmp_path / "runs" / "S1-F2-seed1" / "metrics.json").exists()


def test_a_rerun_does_not_inherit_the_earlier_attempts_queue(tmp_path):
    _, runner = make(tmp_path)
    folder = tmp_path / "runs" / "S5-F2-seed1"
    (folder / "queue").mkdir(parents=True)
    (folder / "queue" / "queue.db").write_text("frames of a failed run")
    assert runner.run_one("S5", "F2", 1)["status"] == "ok"
    assert not (folder / "queue" / "queue.db").exists()
    assert len(list((tmp_path / "runs" / "replaced").glob("S5-F2-seed1-*/queue/queue.db"))) == 1
