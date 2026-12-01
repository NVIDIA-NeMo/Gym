#!/usr/bin/env bash
# Task setup that the shared image does not do. The task healthcheck runs this once
# after the environment starts and before agent setup; it leaves a marker in /opt and
# removes itself at the end.
set -euo pipefail
mkdir -p /app/output
touch /opt/.shellbench-setup-done
rm -rf /app/.shellbench
