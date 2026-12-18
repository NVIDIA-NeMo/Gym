#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# P0.3: a sweep that gave up must not exit 0 with a success banner.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$HERE/../../scripts/03_run_sharded.sh"
pass=0; fail=0
ok()  { echo "  PASS  $1"; pass=$((pass+1)); }
bad() { echo "  FAIL  $1 -- $2"; fail=$((fail+1)); }

grep -q 'incomplete+=(' "$SCRIPT" \
  && ok "T6a give-up is recorded" || bad "T6a give-up is recorded" "shards vanish silently"

# the assertion must sit AFTER the merge (partial data is still written) and exit non-zero
mline=$(grep -n 'merging shard rollouts' "$SCRIPT" | cut -d: -f1)
aline=$(grep -n 'INCOMPLETE:' "$SCRIPT" | cut -d: -f1)
[[ -n "$mline" && -n "$aline" && "$aline" -gt "$mline" ]] \
  && ok "T6b merge still runs before the assertion" || bad "T6b merge still runs before the assertion" "merge=$mline assert=$aline"

awk -v a="$aline" 'NR>a && /^ *exit 1/ {found=1} END {exit !found}' "$SCRIPT" \
  && ok "T6c exits non-zero when incomplete" || bad "T6c exits non-zero when incomplete" "no exit 1 after the banner"

# and the happy path must still be exit 0
awk '/^if \(\( \$\{#incomplete\[@\]\} > 0 \)\); then/,/^fi$/' "$SCRIPT" | grep -q 'exit 1' \
  && ok "T6d exit 1 is inside the incomplete branch only" || bad "T6d exit 1 is inside the incomplete branch only" "unconditional exit"

echo "  --- $pass passed, $fail failed"
exit $(( fail > 0 ))
