#!/usr/bin/env bash
set +e
mkdir -p /logs/verifier
python3 /tests/validators/validate.py > /logs/verifier/validator.log 2>&1
status=$?
cat /logs/verifier/validator.log
python3 - "$status" <<'PY'
import json
import sys
from pathlib import Path

status = int(sys.argv[1])
log = Path("/logs/verifier/validator.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()
try:
    detail = json.loads(log[-1])
    if not isinstance(detail, dict) or type(detail.get("reward")) not in (int, float):
        raise ValueError("validator detail must contain a numeric reward")
    if not 0.0 <= detail["reward"] <= 1.0:
        raise ValueError("validator reward must be finite and between zero and one")
except Exception:
    detail = {"status": "infra_error", "reward": 0.0, "failed_checks": ["validator_log_parse_error"]}
scorecard_path = Path("/logs/verifier/scorecard.json")
if scorecard_path.exists():
    scorecard = json.loads(scorecard_path.read_text(encoding="utf-8"))
    if scorecard.get("status") == "infra_error":
        detail = scorecard
if detail.get("status") == "infra_error":
    scorecard_path.write_text(json.dumps(detail, indent=2) + "\n", encoding="utf-8")
    for name in ("reward.txt", "reward.json"):
        scorecard_path.with_name(name).unlink(missing_ok=True)
    sys.exit(0)
reward = float(detail.get("reward", 0.0))
Path("/logs/verifier/reward.json").write_text(json.dumps({"reward": reward}) + "\n", encoding="utf-8")
Path("/logs/verifier/reward.txt").write_text(f"{reward}\n", encoding="utf-8")
Path("/logs/verifier/reward_detail.json").write_text(json.dumps({"validator_exit": status, "reward": reward, "detail": detail}, sort_keys=True) + "\n", encoding="utf-8")
PY
exit 0
