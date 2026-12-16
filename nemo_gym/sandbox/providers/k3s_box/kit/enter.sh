#!/bin/sh
# Run a command as root of the k3s namespaces that up.sh started. usage: enter.sh <command> [args...]
exec nsenter -t "$(cat /tmp/sre/inner.pid)" -U -m -n -C -- "$@"
