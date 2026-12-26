#!/usr/bin/env python3
"""Run the experiment matrix: 5 setups x 4 faults x 3 seeds (spec section 9).

    ./run_matrix.py [--out runs] [--duration 120] [--setups S1,S3] [--faults F2] [--seeds 1,2]
                    [--recording NAME] [--force] [--dry-run]

Each run, in order:
  1. a fresh ground station (and, in S5, with Multipath TCP on);
  2. the drone app, written a `drone.env` with its labels and the setup's
     mechanisms, started after a short delay;
  3. in that delay: the fault on the drone's wifi interface and, in S5, the
     MPTCP endpoints for the lte interface;
  4. the run lasts --duration seconds, then the drone app gets SIGTERM and
     drains its queue (the fault stays on while it does);
  5. the logs are collected into <out>/<setup>-<fault>-seed<N>/ and the
     metrics computed (metrics.json); at the end summary.csv has one row per run.

A run folder holds mission.jsonl, arrivals.jsonl, netem.events, metrics.json
and run.json. Finished runs (with metrics.json) are skipped unless --force, so
an interrupted matrix can be resumed. PX4 + Gazebo is started once and kept
running; the compose file (docker-compose.yml) defines the networks. A failed
run is recorded and the matrix goes on; the exit status is 1 if any failed. A run
whose drone app had to be killed keeps its metrics but is marked "killed", not ok.
A rerun starts from an empty folder; the earlier attempt moves to <out>/replaced/.

With --recording the drone app replays a flight saved by fly_survey.py --record,
so every run has the same pictures at the same times. The sim is not needed, the
run lasts as long as the recording, and the runs go to runs/<NAME>/.
GPU=1 ./run_matrix.py uses the real model (see docker-compose.yml). Finished runs
are skipped whichever model made them, so give each model its own --out.
Standard library only.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import metrics

HERE = Path(__file__).resolve().parent

# The mechanisms each setup turns on (spec section 9). The drone app refuses a
# setup that disagrees with its switches; tests keep this table equal to its own.
SETUPS: dict[str, dict[str, bool]] = {
    "S1": {"store_and_forward": False, "adaptive_quality": False, "damage_first": False, "multipath_tcp": False},
    "S2": {"store_and_forward": True, "adaptive_quality": False, "damage_first": False, "multipath_tcp": False},
    "S3": {"store_and_forward": True, "adaptive_quality": True, "damage_first": False, "multipath_tcp": False},
    "S4": {"store_and_forward": True, "adaptive_quality": True, "damage_first": True, "multipath_tcp": False},
    "S5": {"store_and_forward": True, "adaptive_quality": True, "damage_first": True, "multipath_tcp": True},
}
FAULTS = ("F1", "F2", "F3", "F4")
SEEDS = (1, 2, 3)

# Fixed addresses from docker-compose.yml.
GS_WIFI, GS_LTE = "172.28.1.10", "172.28.2.10"
DRONE_WIFI, DRONE_LTE = "172.28.1.20", "172.28.2.20"
CAMERA_TOPIC = "camera/image"  # what `gz topic -l` must show before the first run
RECORDINGS = HERE.parent / "onboard" / "recordings"
REPLAY_MARGIN_S = 15  # on top of the recording: loading the app and the model
OUTAGE_S = 30  # F4: link down for this long, in the middle of the run


class Shell:
    """Runs commands. Tests replace it; --dry-run only prints them."""

    def __init__(self, dry_run: bool = False):
        self.dry_run = dry_run

    def run(self, args: list[str], env: dict[str, str] | None = None, check: bool = True) -> str:
        print("+", " ".join(args), flush=True)
        if self.dry_run:
            return ""
        done = subprocess.run(args, env=env, capture_output=True, text=True, check=False)
        if check and done.returncode != 0:
            raise RuntimeError(f"{' '.join(args)} failed ({done.returncode}): {done.stderr.strip()[-400:]}")
        return done.stdout


def interface_for(ip_output: str, address: str) -> str:
    """The interface name that holds `address`, from `ip -o -4 addr show`."""
    for line in ip_output.splitlines():
        fields = line.split()
        if len(fields) >= 4 and fields[2] == "inet" and fields[3].split("/")[0] == address:
            return fields[1].split("@")[0]
    raise RuntimeError(f"no interface has address {address}")


def drone_env(setup: str, fault: str, seed: int) -> str:
    """The drone app's settings for a run, as an env file."""
    lines = [
        f"DRONE_RUN__SETUP={setup}",
        f"DRONE_RUN__FAULT={fault}",
        f"DRONE_RUN__SEED={seed}",
    ]
    for mechanism, on in SETUPS[setup].items():
        lines.append(f"DRONE_SENDER__{mechanism.upper()}__ENABLED={str(on).lower()}")
    if SETUPS[setup]["multipath_tcp"]:  # where to connect when wifi is down
        lines.append(f"DRONE_SENDER__MULTIPATH_TCP__BACKUP_HOST={GS_LTE}")
    return "\n".join(lines) + "\n"


def recording_length_s(folder: Path) -> float:
    """When the recording's last picture is taken, in seconds from its first."""
    index = folder / "index.jsonl"
    if not index.exists():
        raise ValueError(f"no recording at {folder} (make one: docker compose run --rm pilot --record {folder.name})")
    return json.loads(index.read_text().splitlines()[-1])["offset_s"]


class MatrixRunner:
    def __init__(
        self,
        shell: Shell,
        out_dir: Path,
        duration_s: int = 120,
        start_delay_s: int = 8,
        stop_timeout_s: int = 90,
        compose_file: Path = HERE / "docker-compose.yml",
        sleep=time.sleep,
        recording: str | None = None,
    ):
        self.shell = shell
        self.out_dir = Path(out_dir).resolve()
        self.duration_s = duration_s
        self.start_delay_s = start_delay_s
        self.stop_timeout_s = stop_timeout_s
        self.compose_file = compose_file
        self.sleep = sleep
        self.recording = recording

    # -- docker ---------------------------------------------------------

    def compose(self, *args: str, env: dict[str, str] | None = None, check: bool = True) -> str:
        # RECORDING is always set, so one left in the shell or .env cannot switch a live run.
        full_env = {**os.environ, "RECORDING": self.recording or "", **(env or {})}
        return self.shell.run(["docker", "compose", "-f", str(self.compose_file), *args], full_env, check)

    def exec(self, service: str, *cmd: str, env: dict[str, str] | None = None) -> str:
        flags = [f for k, v in (env or {}).items() for f in ("-e", f"{k}={v}")]
        return self.compose("exec", "-T", *flags, service, *cmd)

    # -- the simulator ----------------------------------------------------

    def start_sim(self, wait_s: int = 300) -> None:
        """PX4 + Gazebo, once, and wait until the camera topic exists."""
        self.compose("up", "-d", "px4-gazebo")
        deadline = time.monotonic() + wait_s
        while True:
            topics = self.exec("px4-gazebo", "gz", "topic", "-l") if not self.shell.dry_run else CAMERA_TOPIC
            if CAMERA_TOPIC in topics:
                return
            if time.monotonic() > deadline:
                raise RuntimeError(f"no {CAMERA_TOPIC} topic after {wait_s} s: is the sim running?")
            self.sleep(5)

    # -- one run ----------------------------------------------------------

    def run_dir(self, setup: str, fault: str, seed: int) -> Path:
        return self.out_dir / f"{setup}-{fault}-seed{seed}"

    def is_done(self, setup: str, fault: str, seed: int) -> bool:
        return (self.run_dir(setup, fault, seed) / "metrics.json").exists()

    def run_one(self, setup: str, fault: str, seed: int) -> dict:
        folder = self.run_dir(setup, fault, seed)
        s5 = SETUPS[setup]["multipath_tcp"]
        if not self.shell.dry_run:
            if folder.exists():
                # An earlier attempt. Its disk queue would be sent along with this run's
                # frames, so start clean and keep the old folder in <out>/replaced/.
                old = self.out_dir / "replaced" / f"{folder.name}-{datetime.now(UTC):%Y%m%dT%H%M%S%f}"
                old.parent.mkdir(exist_ok=True)
                folder.rename(old)
            for part in ("gs", "drone", "netem", "queue"):
                (folder / part).mkdir(parents=True, exist_ok=True)
            (folder / "drone.env").write_text(drone_env(setup, fault, seed))

        env = {
            "RUN_DIR": str(folder),
            "DRONE_ENV_FILE": str(folder / "drone.env"),
            "GS_MPTCP": str(s5).lower(),
            "DRONE_START_DELAY_S": str(self.start_delay_s),
        }
        started = datetime.now(UTC)
        info = {"setup": setup, "fault": fault, "seed": seed, "duration_s": self.duration_s,
                "start_delay_s": self.start_delay_s, "started_at": started.isoformat(), "status": "failed",
                "recording": self.recording}
        try:
            self.compose("up", "-d", "--force-recreate", "--no-deps", "ground-station", env=env)
            self.wait_for_ground_station()
            self.compose("up", "-d", "--force-recreate", "--no-deps", "drone-app", env=env)

            # In the start delay: the fault, and the second path for S5.
            drone_ip = self.exec("drone-app", "ip", "-o", "-4", "addr", "show")
            wifi = interface_for(drone_ip, DRONE_WIFI) if not self.shell.dry_run else "eth1"
            self.apply_fault(fault, wifi, seed)
            if s5:
                self.setup_mptcp(drone_ip)

            self.sleep(self.start_delay_s + self.duration_s)
            self.compose("stop", "-t", str(self.stop_timeout_s), "drone-app", env=env)
            info["drone_exit_code"] = self.exit_code("drone-app")
            self.compose("stop", "ground-station", env=env)

            self.collect(folder)
            if not self.shell.dry_run:
                result = metrics.load_run(folder)
                (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
            if info["drone_exit_code"] == 137:  # SIGKILL: it did not end by itself
                info["status"] = "killed"
                info["error"] = f"the drone app was still sending {self.stop_timeout_s} s after SIGTERM"
            else:
                info["status"] = "ok"
        except Exception as e:  # noqa: BLE001 - keep the matrix going; the failure is recorded
            info["error"] = f"{type(e).__name__}: {e}"
            self.compose("stop", "drone-app", "ground-station", env=env, check=False)
        info["ended_at"] = datetime.now(UTC).isoformat()
        if not self.shell.dry_run:
            (folder / "run.json").write_text(json.dumps(info, indent=2) + "\n")
        return info

    def wait_for_ground_station(self, wait_s: int = 60) -> None:
        probe = ("import urllib.request; "
                 "urllib.request.urlopen('http://localhost:9000/api/health', timeout=2)")
        deadline = time.monotonic() + wait_s
        while True:
            try:
                self.exec("ground-station", "python3", "-c", probe)
                return
            except RuntimeError:
                if time.monotonic() > deadline:
                    raise RuntimeError(f"ground station not healthy after {wait_s} s") from None
                self.sleep(1)

    def apply_fault(self, fault: str, iface: str, seed: int) -> None:
        """The fault on the drone's wifi interface. F4's outage is centred in the run."""
        after = max(1, self.start_delay_s + self.duration_s // 2 - OUTAGE_S // 2)
        self.exec(
            "drone-app", "/netem/apply_fault.sh", fault, iface, str(seed),
            env={"NETEM_STATE_DIR": "/netem-state", "F4_AFTER_S": str(after), "F4_DURATION_S": str(OUTAGE_S)},
        )

    def setup_mptcp(self, drone_ip_output: str) -> None:
        """S5: a second path. The drone opens a subflow from its lte address; the
        ground station announces its lte address so the subflow has somewhere to go."""
        drone_lte = interface_for(drone_ip_output, DRONE_LTE) if not self.shell.dry_run else "eth2"
        gs_lte = (interface_for(self.exec("ground-station", "ip", "-o", "-4", "addr", "show"), GS_LTE)
                  if not self.shell.dry_run else "eth1")
        self.exec("ground-station", "ip", "mptcp", "endpoint", "add", GS_LTE, "dev", gs_lte, "signal")
        self.exec("drone-app", "ip", "mptcp", "limits", "set", "subflow", "2", "add_addr_accepted", "2")
        self.exec("drone-app", "ip", "mptcp", "endpoint", "add", DRONE_LTE, "dev", drone_lte, "subflow")

    def exit_code(self, container: str) -> int | None:
        out = self.shell.run(["docker", "inspect", "-f", "{{.State.ExitCode}}", container], check=False)
        return int(out) if out.strip().lstrip("-").isdigit() else None

    def collect(self, folder: Path) -> None:
        """Put the three logs where metrics.py looks for them."""
        if self.shell.dry_run:
            return
        drone_logs = sorted((folder / "drone").glob("*/mission.jsonl"))
        if not drone_logs:
            raise RuntimeError("the drone app wrote no mission.jsonl")
        (folder / "mission.jsonl").write_bytes(drone_logs[-1].read_bytes())
        start = next(json.loads(line) for line in drone_logs[-1].read_text().splitlines()
                     if json.loads(line)["event"] == "mission_start")
        arrivals = folder / "gs" / start["mission_id"] / "arrivals.jsonl"
        # No log means no whole package arrived: a result (0 delivered), not a failed run.
        (folder / "arrivals.jsonl").write_bytes(arrivals.read_bytes() if arrivals.exists() else b"")
        events = sorted((folder / "netem").glob("netem-*.events"))
        (folder / "netem.events").write_text("".join(p.read_text() for p in events))

    # -- the matrix -------------------------------------------------------

    def run_matrix(self, setups, faults, seeds, force: bool = False) -> list[dict]:
        results = []
        cells = [(s, f, n) for s in setups for f in faults for n in seeds]
        for i, (setup, fault, seed) in enumerate(cells, 1):
            name = f"{setup}-{fault}-seed{seed}"
            if not force and self.is_done(setup, fault, seed):
                print(f"[{i}/{len(cells)}] {name}: done already, skipped", flush=True)
                continue
            print(f"[{i}/{len(cells)}] {name}", flush=True)
            info = self.run_one(setup, fault, seed)
            print(f"[{i}/{len(cells)}] {name}: {info['status']}"
                  + (f" ({info['error']})" if "error" in info else ""), flush=True)
            results.append(info)
        return results

    def write_summary(self) -> Path | None:
        folders = sorted(p.parent for p in self.out_dir.glob("*/metrics.json"))
        if not folders or self.shell.dry_run:
            return None
        summary = self.out_dir / "summary.csv"
        args = [*map(str, folders), "--csv", str(summary)]
        if self.recording:  # same pictures in every run: any F1 run has all the damage scores
            args += [a for f in folders if "-F1-" in f.name for a in ("--scores", str(f))][:2]
        metrics.main(args, quiet=True)
        return summary


def parse_list(text: str, allowed, cast=str) -> list:
    values = [cast(x) for x in text.split(",") if x]
    bad = [v for v in values if v not in allowed]
    if bad:
        raise argparse.ArgumentTypeError(f"{bad} not in {list(allowed)}")
    return values


def main(argv: list[str] | None = None, shell: Shell | None = None, sleep=time.sleep) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, help="where the run folders go (default: runs, or runs/<recording>)")
    parser.add_argument("--duration", type=int,
                        help="seconds the drone app runs, before draining (default: 120, or the recording's length)")
    parser.add_argument("--recording", metavar="NAME", help="replay this flight from onboard/recordings in every run")
    parser.add_argument("--start-delay", type=int, default=8, help="seconds between starting the app and its first frame")
    parser.add_argument("--setups", default=",".join(SETUPS))
    parser.add_argument("--faults", default=",".join(FAULTS))
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--force", action="store_true", help="rerun runs that already have metrics.json")
    parser.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    parser.add_argument("--skip-sim", action="store_true", help="the sim is already up: do not start or wait for it")
    args = parser.parse_args(argv)

    if args.recording:
        try:
            length = recording_length_s(RECORDINGS / args.recording)
        except ValueError as e:
            parser.error(str(e))
        needed = math.ceil(length) + REPLAY_MARGIN_S
        if args.duration is None:
            args.duration = needed
        elif args.duration < needed:
            parser.error(f"--duration must be at least {needed} to play the whole recording")
    args.duration = 120 if args.duration is None else args.duration
    args.out = args.out or HERE / "runs" / (args.recording or "")
    if args.duration < OUTAGE_S + 20:
        parser.error(f"--duration must be at least {OUTAGE_S + 20} so the F4 outage fits in the middle")
    try:
        setups = parse_list(args.setups, SETUPS)
        faults = parse_list(args.faults, FAULTS)
        seeds = parse_list(args.seeds, SEEDS, int)
    except (argparse.ArgumentTypeError, ValueError) as e:
        parser.error(str(e))

    runner = MatrixRunner(
        shell or Shell(args.dry_run), args.out, args.duration, args.start_delay,
        sleep=(lambda s: None) if args.dry_run else sleep,
        recording=args.recording,
    )
    if not args.skip_sim and not args.recording:
        runner.start_sim()
    results = runner.run_matrix(setups, faults, seeds, args.force)
    summary = runner.write_summary()
    failed = [r for r in results if r["status"] != "ok"]
    print(f"{len(results) - len(failed)} runs ok, {len(failed)} failed, "
          f"{len(setups) * len(faults) * len(seeds) - len(results)} skipped"
          + (f"; summary: {summary}" if summary else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
