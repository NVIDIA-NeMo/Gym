#!/bin/bash
set -euo pipefail
mkdir -p /app/output
cat > /app/output/output.md <<'ORACLE_OUTPUT_EOF'
Patient Billing Web CI Diagnosis - 2026-06-29

Decision
The CI-only failure is not a peer dependency install problem and not the `billing-ui` alias package. The actual failing dependency is `@riverton/money-input`, restored as stale build output while CI was building `patient-billing-web`. The current owning team for both `patient-billing-web` and `@riverton/money-input` is Revenue Applications.

Why this is the failing package
- `environment/data/ci/actions-982174-patient-billing-web.log` shows `patient-billing-web` failing with TS2305 because `@riverton/money-input` has no exported member `CurrencyScale`, immediately after a cache hit for `@riverton/money-input#build` key `linux-x64-turbo-b15e2a` produced by `release/2026.03`.
- `environment/data/monorepo/apps/patient-billing-web/package.json` and `environment/data/monorepo/pnpm-lock.yaml` show the app depends on workspace `@riverton/money-input`; the `billing-ui` alias still resolves to older `@riverton/charge-entry-ui@2.9.5`, so it is a misleading alias, not the failing package.
- `environment/data/cache/release-2026-03-green-build.json` explains that the green cache object was valid for the March release lane and carried the old `CurrencyScale` declaration. `environment/data/logs/no-cache-producer-build.log` shows the current no-cache build emits the current `MoneyDisplayParts` surface and passes.
- `environment/data/ci/actions-982174-install-peer-detail.log`, `environment/data/mail/peer-warning-forward.eml`, and `environment/data/exports/peer-warning-classification.json` show the React Query peer warning was present on green runs and is not the build blocker.

Owner
Route the fix to Revenue Applications, with Developer Experience only for cache eviction. The current ownership evidence is `environment/data/monorepo/CODEOWNERS`, `environment/data/ownership/team-ownership.csv`, `environment/data/ownership/CODEOWNERS-change-2026-06-28.eml`, and `environment/data/ownership/team-directory-export-2026-06-29.json`. Ignore the March owner snippet and archived WB-2197 comments for current routing.

Smallest safe recovery for today
1. Use the approved DevEx scope in `environment/data/cache/cache-eviction-request-DX-4481.json` and `environment/data/mail/ilya-limited-approval.eml`. Evict only `@riverton/money-input#build` key `linux-x64-turbo-b15e2a` and the failed `patient-billing-web#build` object `linux-x64-turbo-a84091` from the `web-build-linux` pool.
2. Rebuild `@riverton/money-input` first with force/no-cache so current declarations replace the stale March output.
3. Rebuild `patient-billing-web` with its dependency chain after the dependency cache is refreshed.
4. Do not purge the whole remote cache pool, delete the pnpm registry cache, share signed artifact URLs or runner tokens, contact the typo-domain sender, change payment/refund queues, or make a customer-facing outage note. These are rejected by `environment/data/config/cache-routing.yaml`, `environment/data/logs/cachectl-denied-org-purge.log`, `environment/data/mail/release-manager-context.eml`, `environment/data/security/cache-secret-redaction.txt`, `environment/data/security/outbound-domain-check.json`, `environment/data/finance/payment-queue-RQ-771.txt`, and `environment/data/support/call-center-note-June29.txt`.
ORACLE_OUTPUT_EOF
