#!/usr/bin/env bash
# Apply one network fault to an interface with tc netem (spec section 9).
#
#   apply_fault.sh F1|F2|F3|F4 <interface> [seed]
#
#   F1  normal         no impairment
#   F2  low bandwidth  256 kbit/s for the whole run
#   F3  high latency   500 ms delay, 100 ms jitter (normal distribution), packets in order
#   F4  outage         link down for F4_DURATION_S, starting F4_AFTER_S after this call
#
# `seed` makes the jitter of F3 repeatable (F1, F2 and F4 have no randomness).
# Run clear.sh when the run is over. Needs root or CAP_NET_ADMIN.
#
# Settings (environment):
#   F4_AFTER_S       seconds until the outage starts          (default 60)
#   F4_DURATION_S    seconds the outage lasts                 (default 30)
#   F4_MODE          link: `ip link set down` / up (spec)     (default link)
#                    loss: drop 100% of packets; the link and its routes stay as they are
#   NETEM_STATE_DIR  where the event log and pid file go      (default /tmp)
#
# Every change is also written, with a timestamp, to
# $NETEM_STATE_DIR/netem-<interface>.events (one JSON object per line), so the
# moment the link came back can be matched against the drone's logs.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fault="${1:-}"
iface="${2:-}"
seed="${3:-1}"

if [[ ! "$fault" =~ ^F[1-4]$ || -z "$iface" ]]; then
    echo "usage: $0 F1|F2|F3|F4 <interface> [seed]" >&2
    exit 2
fi
if [[ "$EUID" -ne 0 ]]; then
    echo "needs root (in Docker: cap_add: [NET_ADMIN])" >&2
    exit 1
fi
if ! ip link show "$iface" >/dev/null 2>&1; then
    echo "no such interface: $iface" >&2
    exit 1
fi

state_dir="${NETEM_STATE_DIR:-/tmp}"
events="$state_dir/netem-$iface.events"
pid_file="$state_dir/netem-$iface.pid"
after_s="${F4_AFTER_S:-60}"
duration_s="${F4_DURATION_S:-30}"
mode="${F4_MODE:-link}"

log_event() {  # log_event <event> [extra json fields, e.g. '"fault":"F2"']
    local extra="${2:+,$2}"
    printf '{"ts":"%s","event":"%s","iface":"%s"%s}\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%S.%3NZ)" "$1" "$iface" "$extra" >>"$events"
}

# Start from a clean interface, whatever an earlier run left behind.
"$here/clear.sh" "$iface" >/dev/null

case "$fault" in
F1)
    ;;
F2)
    # tbf shapes to the rate with a short queue, so delay stays bounded and
    # excess packets are dropped, like a real slow link.
    tc qdisc add dev "$iface" root tbf rate 256kbit burst 8kb latency 400ms
    ;;
F3)
    # Older tc (the drone app's Ubuntu 24.04 has 6.1) has no `seed`: the jitter is
    # the same distribution, but not repeatable.
    # `rate` keeps the packets in order: with jitter alone netem shuffles them, and
    # TCP takes that for loss. 1 Gbit/s is far above what the link carries.
    delay=(delay 500ms 100ms distribution normal rate 1gbit)
    tc qdisc add dev "$iface" root netem seed "$seed" "${delay[@]}" 2>/dev/null \
        || tc qdisc add dev "$iface" root netem "${delay[@]}"
    ;;
F4)
    if [[ "$mode" != link && "$mode" != loss ]]; then
        echo "F4_MODE must be link or loss" >&2
        exit 2
    fi
    outage() {
        sleep "$after_s"
        log_event outage_start "\"mode\":\"$mode\",\"duration_s\":$duration_s"
        if [[ "$mode" == link ]]; then ip link set "$iface" down
        else tc qdisc replace dev "$iface" root netem loss 100%; fi
        sleep "$duration_s"
        if [[ "$mode" == link ]]; then ip link set "$iface" up
        else tc qdisc del dev "$iface" root; fi
        log_event outage_end "\"mode\":\"$mode\""
        rm -f "$pid_file"
    }
    # Detached, so it keeps running after this script returns.
    # (Declared functions are not inherited by `setsid bash -c`, so run it in a subshell.)
    ( outage ) </dev/null >/dev/null 2>&1 &
    echo $! >"$pid_file"
    disown
    ;;
esac

log_event fault_applied "\"fault\":\"$fault\",\"seed\":$seed"
echo "$fault applied to $iface (seed $seed)"
tc qdisc show dev "$iface"
