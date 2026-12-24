# Simulation

Tools for the experiment runs (spec section 9).

## Running the whole simulation

```bash
docker compose up --build        # PX4 + Gazebo, ground station, drone app, pilot (S1, no fault)
```

Three bridge networks with fixed addresses: `sim` (Gazebo camera and PX4's MAVLink),
`wifi` (drone app to ground station, where the faults go) and `lte` (the second path
for S5). All services must share a `GZ_PARTITION` (default `drone`), or the app sees
no camera topics; check with `gz topic -l` inside the sim.

One compose file, two ways to fly:

```bash
docker compose up                      # live: results are sent as the pictures are taken
RECORDING=michael docker compose up    # record: the flight is saved, then replayed to the ground station
```

With `RECORDING`, a flight already in `onboard/recordings/<name>` is replayed without
flying again; delete the folder to record a new one. Add `GPU=1` to either for the
real model (needs an NVIDIA GPU, and the engine from
`onboard/scripts/create_tensorrt_engine.py`). Both can go in `simulation/.env`.

For the matrix: `GPU=1 ./run_matrix.py --recording michael --out runs/michael-gpu`.

## The experiment matrix

```bash
./run_matrix.py                              # 5 setups x 4 faults x 3 seeds = 60 runs
./run_matrix.py --setups S3 --faults F2 --seeds 1 --duration 90
./run_matrix.py --dry-run                    # print the commands, run nothing
```

Each run starts a fresh ground station and drone app, applies the fault to the
drone's wifi interface during the app's start delay (for S5 also the MPTCP
endpoints on the lte interface), lets the app run for `--duration` seconds
(default 120, at least 50 so F4's 30 s outage fits in the middle), then stops it
with SIGTERM so it drains its queue with the fault still on. Logs are collected
in `runs/<setup>-<fault>-seed<N>/` (`mission.jsonl`, `arrivals.jsonl`,
`netem.events`, `metrics.json`, `run.json`), and `runs/summary.csv` gets one row
per run. A run that already has `metrics.json` is skipped, so an interrupted
matrix resumes (`--force` reruns). A failed run is recorded in its `run.json`
and the matrix goes on. PX4 + Gazebo is started once and kept running
(`--skip-sim` if it already is).

## Metrics

```bash
python3 metrics.py runs/S3-F2-seed1 [runs/...] --csv summary.csv
```

A run folder holds `mission.jsonl` (the drone's log), `arrivals.jsonl` (the
ground station's, from `<data_dir>/<mission_id>/`) and, for F4, `netem.events`.
It prints the paper's metrics as JSON (coverage over time, full-quality share, time
to first report, damage report delay median and p95, the same delay for the 20% most
damaged frames, recovery time, quality mix),
and `--csv` adds one row per run. The definitions are at the top of
`metrics.py`. Standard library only; tests: `pytest simulation/tests`.

Label each run so its logs identify it. Set `DRONE_RUN__SETUP` (S1 to S5),
`DRONE_RUN__FAULT` (F1 to F4) and `DRONE_RUN__SEED`. They are written to the
drone log and name the mission `S3-F2-seed1-<start time>`. A setup that
disagrees with the `DRONE_SENDER__*` switches is refused at startup.

## netem: network faults

One fault per run, applied with `tc netem` to the drone's Wi-Fi interface. In
S5 only the Wi-Fi interface is impaired; the LTE one stays healthy.

| Fault | What it does |
|---|---|
| F1 normal | nothing |
| F2 low bandwidth | 256 kbit/s for the whole run (`tbf`, 400 ms max queue) |
| F3 high latency | 500 ms delay, 100 ms jitter, normal distribution, packets kept in order |
| F4 outage | link down for 30 s, starting part-way through the run |

```bash
netem/apply_fault.sh F3 eth0 2       # fault, interface, seed
netem/clear.sh eth0                  # after the run
```

- **Seed:** makes F3's jitter repeatable. Only where `tc` supports it: the drone app's image
  (iproute2 6.1) does not, so there F3's jitter differs from run to run. F1, F2 and F4 have no randomness.
- **F4 timing:** `F4_AFTER_S` (default 60) is the delay before the outage and
  `F4_DURATION_S` (default 30) its length. Set `F4_AFTER_S` to about half the
  run, so the outage lands in the middle. The script returns at once; the
  outage runs in the background, and `clear.sh` cancels it.
- **F4 mode:** `F4_MODE=link` (default) uses `ip link set down` / `up`, as the
  spec says. Linux drops the interface's routes when it goes down, and only the
  directly connected subnet comes back on `up`. That is fine when the ground
  station is on the same Docker network, but a default route through that
  interface would not return. `F4_MODE=loss` drops 100% of packets instead and
  leaves the link and routes alone.
- **Event log:** every change is appended, with a UTC timestamp, to
  `$NETEM_STATE_DIR/netem-<interface>.events` (default `/tmp`), as JSON lines:
  `fault_applied`, `outage_start`, `outage_end` and `fault_cleared`. The
  `outage_end` time is the moment the link came back, which the recovery-time
  metric needs. Copy the file into the run's log folder.

Needs root or `CAP_NET_ADMIN`; in Docker add `cap_add: [NET_ADMIN]` to the
service that runs the scripts.

### Trying it without root

An unprivileged network namespace is enough, with a dummy interface:

```bash
unshare -Urn bash -c '
  ip link add d0 type dummy && ip link set d0 up
  netem/apply_fault.sh F3 d0 5
'
```

(The `unshare` shell disappears when the command ends, and so does `d0`.)
