#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier
set +e
pytest /tests/test_outputs.py -v -rA -s -p no:randomly -p no:cacheprovider 2>&1 | tee /logs/verifier/pytest_output.txt
status=${PIPESTATUS[0]}
set -e
if [ "$status" -eq 0 ]; then echo "1.0" > /logs/verifier/reward.txt; else echo "0.0" > /logs/verifier/reward.txt; fi
cat /logs/verifier/reward.txt
exit 0
