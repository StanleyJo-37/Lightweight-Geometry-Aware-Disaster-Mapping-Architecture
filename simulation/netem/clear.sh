#!/usr/bin/env bash
# Remove any fault from an interface: cancel a pending F4 outage, bring the
# link up and delete the tc qdisc. Safe to run when nothing is applied.
#
#   clear.sh <interface>
set -euo pipefail

iface="${1:-}"
if [[ -z "$iface" ]]; then
    echo "usage: $0 <interface>" >&2
    exit 2
fi
if [[ "$EUID" -ne 0 ]]; then
    echo "needs root (in Docker: cap_add: [NET_ADMIN])" >&2
    exit 1
fi

state_dir="${NETEM_STATE_DIR:-/tmp}"
pid_file="$state_dir/netem-$iface.pid"

if [[ -f "$pid_file" ]]; then
    pid="$(cat "$pid_file")"
    # Stop the outage subshell and its sleep.
    pkill -P "$pid" 2>/dev/null || true
    kill "$pid" 2>/dev/null || true
    rm -f "$pid_file"
fi

ip link set "$iface" up
tc qdisc del dev "$iface" root 2>/dev/null || true
printf '{"ts":"%s","event":"fault_cleared","iface":"%s"}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%S.%3NZ)" "$iface" >>"$state_dir/netem-$iface.events"
echo "cleared $iface"
