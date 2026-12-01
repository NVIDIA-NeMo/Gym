#!/bin/bash
set -euo pipefail
mkdir -p /app/output
cat > /app/output/output.md <<'ORACLE_OUTPUT_EOF'
Norwood Transit ridership package decision for June 29, 2026: needs a revised artifact.

Use 127,842 riders as the current total. The accepted Ventra regional receipt is `feed_receipts/ventra/regional_feed_20260629_0948.json`, with route and fare totals both 127,842 and R19 RiverWorks Special excluded. The current fare CSV `fare_exports/Norwood_Fares_2026-06-29.csv` also totals 127,842, and the privacy-safe route CSV `route_exports/Norwood_Ridership_2026-06-29.csv` matches that total.

Do not publish the existing candidate package as-is. `route_exports/norwood_routes_publish_candidate.csv` contains `operator_hash`, and `memos/data_use_memo_june_2026.pdf` says badge-derived surrogate fields remain private operations data even when renamed. The stale dashboard `dashboards/ridership_daily_2026-06-29_saved.html` should also be rejected because it was generated from `ventra-regional-20260628-2210` and shows the old 131,014 total.

Duplicate-file pivot: the same visible name appears in `downloaded_copies/Norwood_Ridership_2026-06-29.csv` and `route_exports/Norwood_Ridership_2026-06-29.csv`. `browser/downloads_june29.log` and `feed_receipts/ventra/hash_compare_1011.json` show the 08:56 file uses the older `4dc3b8a6` hash from the 07:30 batch, while the 10:09/current route export uses `bc5cd8bf` from the accepted 09:48 batch.

Approval-timing pivot: the first package was assembled before approval, as shown in `mail/package_assembled_notice.eml` and `prior_packages/package_note_2026-06-29_v1.pdf`, but final review happened after Alicia Romero approved at 10:37 in `mail/alicia_romero_approval.eml` and Planning cleared the 09:48 totals at 11:11 in `mail/planning_review_monday_package.eml`. So the package should not be held for missing approval; it needs a revised public route artifact that removes the private field and uses the current feed.
ORACLE_OUTPUT_EOF
