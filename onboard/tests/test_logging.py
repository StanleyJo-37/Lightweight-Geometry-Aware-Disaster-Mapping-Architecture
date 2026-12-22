import json

from app.utils.logging import MissionLogger


def test_console_prints_a_short_line_and_file_keeps_full_record(tmp_path, capsys):
    log = MissionLogger(tmp_path / "m.jsonl", console=True).open()
    log.mission_start("abc123", {"big": "x" * 500})
    log.ack(3, "high", "quick", 1000, 12.5)
    log.close()

    lines = capsys.readouterr().err.splitlines()
    assert lines[1].split()[1:3] == ["ack", "seq=3"]
    assert "quality=high" in lines[1] and "latency_ms=12.5" in lines[1]
    assert len(lines[0]) < 200 and lines[0].endswith("…")  # long config is cut
    first = json.loads((tmp_path / "m.jsonl").read_text().splitlines()[0])
    assert len(first["config"]["big"]) == 500                # file is untouched


def test_console_is_off_by_default(tmp_path, capsys):
    log = MissionLogger(tmp_path / "m.jsonl").open()
    log.inference_done(0, 1.0)
    log.close()
    assert capsys.readouterr().err == ""


def test_mission_start_records_mission_id_and_run(tmp_path):
    import json

    from app.utils.logging import MissionLogger

    path = tmp_path / "m.jsonl"
    log = MissionLogger(path).open()
    log.mission_start("abc", {}, mission_id="S3-F2-seed1-x", run={"setup": "S3", "fault": "F2", "seed": 1})
    log.close()
    rec = json.loads(path.read_text())
    assert rec["mission_id"] == "S3-F2-seed1-x"
    assert rec["run"] == {"setup": "S3", "fault": "F2", "seed": 1}
