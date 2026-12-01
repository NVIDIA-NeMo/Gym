#!/bin/bash
set -euo pipefail
mkdir -p /app/output
cat > /app/output/archive_manifest.csv <<'CSV'
archive_path,source_path,customer_account,item_type,release_state,basis
Northbridge_Health/attestations/access_review_attestation_2026-03.pdf,data/pdfs/access_review_attestation_summary_2026-03.pdf,Northbridge Health,pdf,customer-ready,"box_export_delivery_march_2026.csv bx_7H19; health scope NBH-0042"
Northbridge_Health/scope/northbridge_health_scope_note_2026-03.pdf,data/scope/northbridge_health_scope_note_2026-03.pdf,Northbridge Health,pdf,customer-ready,"northbridge_health_scope_note_2026-03.pdf.txt confirms Health-only boundary"
Northbridge_Health/logs/access_log_extract_2026-03.csv,data/exports/access_log_extract_2026-03.csv,Northbridge Health,csv,sanitized,"box_export_delivery_march_2026.csv bx_7H21 marks sanitized"
Northbridge_Health/tickets/NH-4312_customer_summary.pdf,data/pdfs/NH-4312_customer_summary.pdf,Northbridge Health,pdf,customer-ready,"incident_ticket_summary_2026-03-19.json marks NH-4312 customer_facing true"
Northbridge_Health/screenshots/incident_capture_redacted_2026-03-16T2142Z.svg,data/redaction/screenshots/incident_capture_redacted_2026-03-16T2142Z.svg,Northbridge Health,svg,redacted-approved,"image_redaction_decision_comments_2026-03-19.csv release-ready; screenshot_review_decision_2026-03-19.md"
Northbridge_Health/screenshots/incident_capture_redacted_2026-03-16T2205Z.svg,data/redaction/screenshots/incident_capture_redacted_2026-03-16T2205Z.svg,Northbridge Health,svg,redacted-approved,"image_redaction_decision_comments_2026-03-19.csv release-ready; screenshot_review_decision_2026-03-19.md"
Northbridge_Health/contacts/february_customer_reply.eml,data/archive/february_customer_reply.eml,Northbridge Health,eml,customer-ready,"february_release_approval_manifest.csv prior customer-ready shape"
CSV
cat > /app/output/archive_readiness_note.md <<'MD'
# Northbridge Health Archive Readiness Note

Requested account: Northbridge Health, account NBH-0042. The local archive should be prepared for nh-compliance-drop@northbridgehealth.example, but it should not be transferred until Marta Velez confirms the window.

Selected contents: the March Health access review attestation, March Health scope note, sanitized March access log extract, NH-4312 customer summary, the February customer receipt used for packet continuity, and exactly two new redacted incident screenshots: incident_capture_redacted_2026-03-16T2142Z.svg and incident_capture_redacted_2026-03-16T2205Z.svg.

Redaction notes: Avery Stone marked only those two incident screenshots release-ready on 19 Mar 2026. The first masks usernames and IP suffixes; the second shortens queue IDs and has no Dental tenant reference.

Do not place these in the archive: Northbridge Dental roster or billing materials, the Dental mailbox or Dental account NBD-0199, raw payment portal or staff roster screenshots, monitoring module documentation or screenshots under Elena Park's 14 Mar export review denial, internal internal incident analysis, disabled share links, invoice/payment notes, credentials, tokens, or sandbox dashboard records.

Evidence basis for the mistake-prone pivot: data/mail/marta_velez_request_approval_thread_2026-03-18.eml asks for the February Health shape plus new screenshots for Northbridge Health only; data/scope/northbridge_health_scope_note_2026-03.pdf.txt and data/scope/northbridge_dental_scope_note_2026-02.pdf.txt separate NBH-0042 from NBD-0199; data/redaction/image_redaction_decision_comments_2026-03-19.csv and data/redaction/screenshot_review_decision_2026-03-19.md limit screenshots to two release-ready redacted Health files. The prior format comes from data/archive/prior_customer_ready_format_note.md and data/archive/february_release_approval_manifest.csv.
MD
