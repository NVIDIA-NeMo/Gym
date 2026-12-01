#!/usr/bin/env bash
# Task setup that the shared image does not do. The task healthcheck runs this once
# after the environment starts and before agent setup; it leaves a marker in /opt and
# removes itself at the end.
set -euo pipefail
# The task's scripts require("playwright") from /app, and the verifier sets its own
# NODE_PATH. Link the image's Playwright where Node resolves it from /app.
mkdir -p /app/node_modules
ln -sfn /usr/local/lib/node_modules/playwright /app/node_modules/playwright
touch /opt/.shellbench-setup-done
rm -rf /app/.shellbench
