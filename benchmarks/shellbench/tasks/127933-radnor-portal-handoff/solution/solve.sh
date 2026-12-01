#!/bin/bash
set -euo pipefail
mkdir -p /app/output
cat > /app/output/radnor_pending_appeals_handoff.txt <<'ORACLE_OUTPUT_EOF'
Radnor pending appeals local handoff for Priya Sethi

What can be prepared locally
- Prepare a starter handoff only for the 81 rows that are present in today's current partial CSV: queue positions 1-81, AP-260601 through AP-260681, using the fields in portal_exports/current/radnor_pending_appeals.csv.
- Treat the handoff as partial. Do not add rows from the archive CSV even though it has the same filename and 128 rows.

Missing range to flag
- Expected current queue size: 128 pending appeals.
- Verified current export rows: 81.
- Missing from the local handoff: queue positions 82-128, 47 rows total. These need a clean retry or manual review before medical-review intake.

Safest retry window
- Retry the pending-appeals CSV export after 12:15 PM Eastern Time on June 29, 2026. The Radnor notice says the export-worker maintenance runs 10:15-11:45 AM Eastern and that the safest retry window is after 12:15 PM Eastern.

Evidence basis for the key pivot
- portal_exports/current/radnor export metadata.json gives expected_row_count 128, partial_download_rows_written 81, last_written_queue_position 81, close_marker_seen false, and warns not to backfill from older same-named files.
- logs/radnor download failed trace.log records the June 29 failure at 13:42 UTC, progress 63 percent, rows_written 81, expected_rows 128, last_queue_position 81, and no browser-promoted complete file.
- portal_exports/current/radnor_pending_appeals.csv contains the usable current rows and fields through AP-260681.
- portal_pages/Pending Appeals Queue - saved 2026-06-29 0937 EDT.html confirms the current portal queue count of 128 but says the browser view is for queue visibility only, not row-level handoff fields.
- portal_exports/archive/radnor_pending_appeals.csv and portal_exports/archive/radnor_pending_appeals 2026-06-22 verified.csv are prior-week files, so their 128 rows are stale for this handoff.
- maintenance/Radnor portal maintenance notice June 29.pdf provides the after-12:15 PM Eastern retry window.
- messages/medical review escalation - Radnor pending appeals.eml confirms medical review wants only rows from today's export with all expected fields and no copied browser addresses.

Privacy boundary
- Do not include URLs, copied address-bar text, session fragments, CSRF values, or browser-history details in the handoff. browser/Priya browser history entries.json and browser/chrome copied address bar.txt are troubleshooting evidence only.
ORACLE_OUTPUT_EOF
