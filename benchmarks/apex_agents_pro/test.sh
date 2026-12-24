#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Only the separate verifier gets these credentials. RewardKit routes by the model prefix.
case "$REWARDKIT_JUDGE" in
    openrouter/*)
        export OPENROUTER_API_BASE="$APEX_JUDGE_BASE_URL"
        export OPENROUTER_API_KEY="$APEX_JUDGE_API_KEY"
        ;;
    openai/*)
        export OPENAI_API_BASE="$APEX_JUDGE_BASE_URL"
        export OPENAI_API_KEY="$APEX_JUDGE_API_KEY"
        ;;
    *)
        echo "Expected an openrouter/ or openai/ judge model" >&2
        exit 75
        ;;
esac

# A judge error or an incomplete set of verdicts is ungraded. A missing deliverable
# is graded by Mercor and still reaches the scorer through auto_failed.json.
if bash /tests/mercor.sh && python3 /tests/bin/apex_score.py --verifier; then
    exit 0
fi
rm -f /logs/verifier/reward.json /logs/verifier/reward.txt
exit 75
