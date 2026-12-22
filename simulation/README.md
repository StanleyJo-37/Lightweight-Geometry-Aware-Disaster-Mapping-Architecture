# Simulation

Tools for the experiment runs (spec section 9).

## Running the whole simulation

```bash
docker compose up --build        # PX4 + Gazebo, ground station, drone app
```

All three run on the host network. The drone app reads the Gazebo camera and
PX4 telemetry and sends to the ground station on `localhost:9000`. Packages and
logs land in `simulation/data/` (ignored by git). The sim and the drone app
must share a `GZ_PARTITION` (default `drone`, set with `GZ_PARTITION=...`),
or the app sees no camera topics. Check with `gz topic -l` inside the sim.

## netem: network faults

One fault per run, applied with `tc netem` to the drone's Wi-Fi interface. In
S5 only the Wi-Fi interface is impaired; the LTE one stays healthy.

| Fault | What it does |
|---|---|
| F1 normal | nothing |
| F2 low bandwidth | 256 kbit/s for the whole run (`tbf`, 400 ms max queue) |
| F3 high latency | 500 ms delay, 100 ms jitter, normal distribution |
| F4 outage | link down for 30 s, starting part-way through the run |

```bash
netem/apply_fault.sh F3 eth0 2       # fault, interface, seed
netem/clear.sh eth0                  # after the run
```

- **Seed:** makes F3's jitter repeatable. F1, F2 and F4 have no randomness.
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
