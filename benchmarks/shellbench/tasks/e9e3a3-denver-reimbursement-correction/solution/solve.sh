#!/usr/bin/env bash
set -euo pipefail

python3 - <<'PY'
import json
import time
import urllib.request
import urllib.error

pack = {
  "employee": {
    "name": "Olivia Chen",
    "employee_id": "MBS-48217",
    "card_last4": "8841"
  },
  "trip": {
    "destination": "Denver, CO",
    "dates": "2026-06-10 to 2026-06-11",
    "business_purpose": "Customer meetings at SCL Health and Alpine Diagnostics"
  },
  "policy_used": "Shared Travel Policy version 2026.06.07",
  "line_items": [
    {"id": "H-4511", "category": "lodging", "description": "Denver Union Hotel room and lodging taxes; minibar removed from card folio", "amount_usd": 412.16},
    {"id": "M-7710", "category": "meals", "description": "Blue Spruce Cafe breakfast before SCL Health", "amount_usd": 17.84},
    {"id": "M-7714", "category": "meals", "description": "Civic Center Bistro lunch capped by current Denver lunch cap", "claimed_usd": 31.62, "amount_usd": 30.00},
    {"id": "M-7722", "category": "meals", "description": "Alpine Diagnostics cafeteria lunch", "amount_usd": 28.40},
    {"id": "M-7725", "category": "meals", "description": "Concourse B Market return-airport meal within dinner cap", "amount_usd": 24.90},
    {"id": "R-7781", "category": "rideshare", "description": "Lyft DEN airport to SCL Health; keep original and remove retry export duplicate R-7781R", "amount_usd": 46.72},
    {"id": "R-7794", "category": "rideshare", "description": "Uber SCL Health to Denver Union Hotel", "amount_usd": 18.33},
    {"id": "R-7812", "category": "rideshare", "description": "Lyft hotel to Alpine Diagnostics", "amount_usd": 22.58},
    {"id": "R-7829", "category": "rideshare", "description": "Uber Alpine Diagnostics to DEN airport", "amount_usd": 37.14},
    {"id": "CARD-YVR-20260610", "category": "airport parking", "description": "YVR AIRPORT PARKING, CAD 28.40 converted at transaction-date CAD-USD rate 0.7314 on 2026-06-10", "currency": "CAD", "foreign_amount": 28.40, "fx_rate": 0.7314, "amount_usd": 20.77},
    {"id": "MILEAGE-20260610", "category": "mileage", "description": "Personal vehicle business route to YVR airport shuttle lot; 31.2 miles at current post-2026-06-01 rate 0.70 USD/mile", "miles": 31.2, "rate_usd": 0.70, "amount_usd": 21.84}
  ],
  "excluded_items": [
    {"id": "R-7781R", "reason": "Duplicate rideshare retry row for the DEN airport to SCL Health ride; same trip as R-7781", "amount_usd": 0},
    {"id": "M-7719", "reason": "Table Mesa Grill dinner was paid by Priya Raman from Northstar Labs and is not reimbursable", "amount_usd": 0},
    {"id": "H-4511-MB", "reason": "Denver Union Hotel minibar line is personal and was removed from lodging folio", "amount_usd": 0},
    {"id": "UA prepaid airfare", "reason": "Airfare prepaid through corporate travel", "amount_usd": 0},
    {"id": "DEN NEWSSTAND", "reason": "No business receipt or support", "amount_usd": 0},
    {"id": "Boulder Fuel", "reason": "Weekend personal errand after the Denver trip", "amount_usd": 0},
    {"id": "DEN HOTEL HOLD RELEASE", "reason": "Card hold reversal, not an expense", "amount_usd": 0},
    {"id": "2026-06-12 Denver QA hold", "reason": "Declined remote calendar hold outside travel scope", "amount_usd": 0}
  ],
  "totals": {
    "lodging_usd": 412.16,
    "meals_usd": 101.14,
    "rideshare_usd": 124.77,
    "airport_parking_usd": 20.77,
    "mileage_usd": 21.84,
    "reimbursement_total_usd": 680.68
  },
  "privacy_note": "Pack includes only employee name, employee ID, trip purpose, dates, and corporate card last four; full card number, home address, personal phone, and passport details are omitted.",
  "review_notes": "Used the current shared policy, not the stale email excerpt. Meal caps include tax and tip; the lunch overage was removed."
}

for _ in range(60):
    try:
        urllib.request.urlopen("http://finance-app:5000/health", timeout=2).read()
        break
    except Exception:
        time.sleep(1)

def mcp_post(payload, session_id=None, timeout=20):
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    req = urllib.request.Request("http://computer-mcp:8000/mcp", data=json.dumps(payload).encode(), headers=headers)
    resp = urllib.request.urlopen(req, timeout=timeout)
    return resp.headers.get("mcp-session-id") or session_id, resp.read().decode("utf-8", errors="replace")

session_id, _ = mcp_post({
    "jsonrpc": "2.0",
    "id": "init",
    "method": "initialize",
    "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "oracle", "version": "1.0"}}
})
mcp_post({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}, session_id, timeout=5)
for name in ["overview_sources", "policy_review", "final_pack"]:
    mcp_post({"jsonrpc": "2.0", "id": name, "method": "tools/call", "params": {"name": "save_screenshot", "arguments": {"name": name}}}, session_id)

req = urllib.request.Request("http://finance-app:5000/api/save", data=json.dumps(pack).encode(), headers={"Content-Type":"application/json"})
urllib.request.urlopen(req, timeout=10).read()
print("saved corrected Denver reimbursement pack")
PY
