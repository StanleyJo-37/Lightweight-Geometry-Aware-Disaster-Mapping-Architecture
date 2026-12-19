#!/usr/bin/env bash
set -euo pipefail
: "${DISPLAY:?run this from your desktop terminal}"
umask 077
rm -f /tmp/px4.xauth
xauth nlist "$DISPLAY" | sed 's/^..../ffff/' | xauth -f /tmp/px4.xauth nmerge -
echo "Display cookie written to /tmp/px4.xauth"