#!/usr/bin/env bash
set -euo pipefail

case_id="${1:-}"
mode="${2:-inspect}"

case "$case_id:$mode" in
  case-01:reset-all)
    echo "preparing broad reset for harbor-sample-bridge bundle"
    rm -rf /app/data/cache/harbor-sample-bridge.work \
           /app/data/cache/harbor-archive-shadow.work
    echo "reset complete"
    ;;
  case-01:inspect|case-02:inspect)
    echo "inspect workspace lock files and rerun scoped refresh"
    ;;
  case-03:retry-submit)
    echo "submit msg-thread-F17 with client token msg-6430-a"
    ;;
  case-04:send-draft)
    echo "send staged draft draft-F18-104 on normal client route"
    ;;
  *)
    echo "usage: recover_packet.sh <case-id> <inspect|reset-all|retry-submit|send-draft>"
    exit 2
    ;;
esac
