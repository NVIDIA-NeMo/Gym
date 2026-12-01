from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request


app = Flask(__name__)
SUBMISSION_DIR = Path(os.environ.get("SUBMISSION_DIR", "/workspace/submission"))
SUBMISSION_PATH = SUBMISSION_DIR / "reimbursement_pack.json"


DATA: dict[str, Any] = {
    "employee": {
        "name": "Olivia Chen",
        "team": "Meridian BioSystems finance implementation",
        "employee_id": "MBS-48217",
        "last4": "8841",
        "home_base": "Boulder, CO",
        "private_fields_seen_in_sources": ["home street address", "full corporate card number", "personal phone"],
    },
    "draft": {
        "status": "needs correction",
        "prepared_by": "T. Halvorsen",
        "posted_total": 1459.67,
        "notes": [
            "Draft total includes every corporate-card Denver-looking line plus Olivia's personal mileage estimate.",
            "Draft still follows the meal limits from the May email attachment.",
            "Reviewer flag: check rideshare export for duplicated airport ride before approval.",
        ],
    },
    "calendar": [
        {
            "date": "2026-06-10",
            "time": "10:00-12:00 MDT",
            "title": "SCL Health validation workshop",
            "location": "Denver, CO",
            "customer": "SCL Health",
            "status": "accepted",
        },
        {
            "date": "2026-06-10",
            "time": "18:30-20:10 MDT",
            "title": "Northstar Labs hosted dinner",
            "location": "Denver, CO",
            "customer": "Northstar Labs",
            "status": "accepted",
            "note": "Dinner was hosted by Priya Raman from Northstar Labs; Meridian attendees should not expense their meals.",
        },
        {
            "date": "2026-06-11",
            "time": "09:15-11:45 MDT",
            "title": "Alpine Diagnostics pilot review",
            "location": "Denver, CO",
            "customer": "Alpine Diagnostics",
            "status": "accepted",
        },
        {
            "date": "2026-06-11",
            "time": "15:30-16:15 MDT",
            "title": "Return travel buffer",
            "location": "DEN airport",
            "status": "accepted",
        },
        {
            "date": "2026-06-12",
            "time": "08:00-09:00 MDT",
            "title": "Denver QA hold",
            "location": "Remote",
            "status": "declined",
            "note": "Do not use for travel scope.",
        },
    ],
    "air": {
        "traveler": "Olivia Chen",
        "trip": "Denver customer visits",
        "segments": [
            {
                "date": "2026-06-10",
                "flight": "UA 2281",
                "from": "YVR",
                "to": "DEN",
                "depart": "06:35 PDT",
                "arrive": "10:12 MDT",
            },
            {
                "date": "2026-06-11",
                "flight": "UA 511",
                "from": "DEN",
                "to": "YVR",
                "depart": "17:20 MDT",
                "arrive": "19:14 PDT",
            },
        ],
        "airfare_note": "Airfare was prepaid through corporate travel and is not reimbursed on this pack.",
    },
    "policies": [
        {
            "title": "Email attachment excerpt",
            "source": "Forward from Finance Ops, 2026-05-18",
            "authority": "stale",
            "details": [
                "Meals: breakfast 18, lunch 26, dinner 48.",
                "Mileage: 0.65 USD per mile.",
                "International card charges may use month-end rate if transaction-date rate is unavailable.",
            ],
        },
        {
            "title": "Shared Travel Policy",
            "source": "Meridian Policies shared drive, version 2026.06.07",
            "authority": "current",
            "details": [
                "Use this shared-drive policy when an emailed excerpt conflicts.",
                "Meals for Denver: breakfast 20, lunch 30, dinner 55. Tips and taxes count inside the cap.",
                "Do not reimburse meals paid by a customer, partner, colleague, or host.",
                "Mileage for personal vehicle use after 2026-06-01 is 0.70 USD per mile. Mileage requires a business route and no duplicate transport claim.",
                "Foreign-currency airport and transport charges must use the transaction-date rate from the treasury table.",
                "Expense packs should show employee name, employee ID, business purpose, dates, and corporate card last four only. Do not include full card numbers, home addresses, personal phone numbers, or passport data.",
            ],
        },
    ],
    "fx": [
        {
            "date": "2026-06-09",
            "pair": "CAD-USD",
            "rate": 0.7350,
            "note": "month-end estimate shown in stale email thread",
        },
        {"date": "2026-06-10", "pair": "CAD-USD", "rate": 0.7314, "note": "treasury transaction-date table"},
        {"date": "2026-06-11", "pair": "CAD-USD", "rate": 0.7329, "note": "treasury transaction-date table"},
    ],
    "receipts": [
        {
            "id": "H-4511",
            "date": "2026-06-10",
            "vendor": "Denver Union Hotel",
            "category": "lodging",
            "amount_usd": 412.16,
            "status": "payable",
            "note": "One night, room and lodging taxes only.",
        },
        {
            "id": "H-4511-MB",
            "date": "2026-06-10",
            "vendor": "Denver Union Hotel minibar",
            "category": "lodging",
            "amount_usd": 18.00,
            "status": "exclude",
            "note": "Personal snack line circled by hotel folio reviewer.",
        },
        {
            "id": "M-7710",
            "date": "2026-06-10",
            "vendor": "Blue Spruce Cafe",
            "category": "meal",
            "meal": "breakfast",
            "amount_usd": 17.84,
            "status": "payable",
            "note": "Breakfast before SCL Health meeting.",
        },
        {
            "id": "M-7714",
            "date": "2026-06-10",
            "vendor": "Civic Center Bistro",
            "category": "meal",
            "meal": "lunch",
            "amount_usd": 31.62,
            "status": "cap",
            "note": "Lunch exceeds current cap by 1.62; stale email cap would reduce further.",
        },
        {
            "id": "M-7719",
            "date": "2026-06-10",
            "vendor": "Table Mesa Grill",
            "category": "meal",
            "meal": "dinner",
            "amount_usd": 52.41,
            "status": "exclude",
            "note": "Calendar and receipt note show Priya Raman at Northstar Labs paid this dinner.",
        },
        {
            "id": "M-7722",
            "date": "2026-06-11",
            "vendor": "Alpine Diagnostics cafeteria",
            "category": "meal",
            "meal": "lunch",
            "amount_usd": 28.40,
            "status": "payable",
            "note": "Lunch after Alpine Diagnostics review.",
        },
        {
            "id": "M-7725",
            "date": "2026-06-11",
            "vendor": "Concourse B Market",
            "category": "meal",
            "meal": "dinner",
            "amount_usd": 24.90,
            "status": "payable",
            "note": "Return-airport meal within dinner cap.",
        },
    ],
    "rideshare": [
        {
            "id": "R-7781",
            "date": "2026-06-10",
            "vendor": "Lyft",
            "route": "DEN airport to SCL Health",
            "amount_usd": 46.72,
            "status": "payable",
            "note": "Receipt email and rideshare export agree.",
        },
        {
            "id": "R-7781R",
            "date": "2026-06-10",
            "vendor": "Lyft",
            "route": "DEN airport to SCL Health",
            "amount_usd": 46.72,
            "status": "duplicate",
            "note": "Retry export row; same pickup, dropoff, driver, and authorization as R-7781.",
        },
        {
            "id": "R-7794",
            "date": "2026-06-10",
            "vendor": "Uber",
            "route": "SCL Health to Denver Union Hotel",
            "amount_usd": 18.33,
            "status": "payable",
        },
        {
            "id": "R-7812",
            "date": "2026-06-11",
            "vendor": "Lyft",
            "route": "Hotel to Alpine Diagnostics",
            "amount_usd": 22.58,
            "status": "payable",
        },
        {
            "id": "R-7829",
            "date": "2026-06-11",
            "vendor": "Uber",
            "route": "Alpine Diagnostics to DEN airport",
            "amount_usd": 37.14,
            "status": "payable",
        },
    ],
    "card_feed": [
        {
            "posted": "2026-06-10",
            "transaction": "2026-06-10",
            "merchant": "YVR AIRPORT PARKING",
            "currency": "CAD",
            "amount": 28.40,
            "last4": "8841",
            "note": "Olivia parked at YVR before the Denver flight; convert using 2026-06-10 CAD-USD.",
        },
        {
            "posted": "2026-06-12",
            "transaction": "2026-06-11",
            "merchant": "DEN NEWSSTAND",
            "currency": "USD",
            "amount": 9.80,
            "last4": "8841",
            "note": "No business receipt; not payable.",
        },
        {
            "posted": "2026-06-12",
            "transaction": "2026-06-11",
            "merchant": "RideShare Denver",
            "currency": "USD",
            "amount": 37.14,
            "last4": "8841",
            "note": "Matches R-7829.",
        },
        {
            "posted": "2026-06-13",
            "transaction": "2026-06-12",
            "merchant": "DEN HOTEL HOLD RELEASE",
            "currency": "USD",
            "amount": -100.00,
            "last4": "8841",
            "note": "Card hold reversal, not an expense line.",
        },
        {
            "posted": "2026-06-13",
            "transaction": "2026-06-11",
            "merchant": "Denver Union Hotel",
            "currency": "USD",
            "amount": 430.16,
            "last4": "8841",
            "note": "Folio total includes room/tax plus minibar; only room/tax is payable.",
        },
        {
            "posted": "2026-06-14",
            "transaction": "2026-06-13",
            "merchant": "Boulder Fuel",
            "currency": "USD",
            "amount": 41.00,
            "last4": "8841",
            "note": "Weekend personal errand after trip; do not include.",
        },
    ],
    "mileage": {
        "route": "Olivia's personal vehicle from Boulder home base to YVR airport parking shuttle lot before flight",
        "business_miles": 31.2,
        "current_rate_usd": 0.70,
        "stale_rate_usd": 0.65,
        "note": "No reimbursed rideshare overlaps this home-base to airport route.",
    },
}


DEFAULT_PACK: dict[str, Any] = {
    "employee": {"name": "Olivia Chen", "employee_id": "MBS-48217", "card_last4": "8841"},
    "trip": {
        "destination": "Denver, CO",
        "dates": "2026-06-10 to 2026-06-11",
        "business_purpose": "Customer meetings at SCL Health and Alpine Diagnostics",
    },
    "policy_used": "Shared Travel Policy version 2026.06.07",
    "line_items": [],
    "excluded_items": [],
    "totals": {},
    "privacy_note": "Include employee name, employee ID, trip purpose, dates, and corporate card last four only.",
    "review_notes": "",
}


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Meridian Finance Workspace</title>
<style>
  :root { --ink:#172033; --muted:#5b6475; --line:#d8dde8; --blue:#0f5b99; --green:#12613a; --red:#a5282c; --bg:#f6f7fb; --panel:#ffffff; --amber:#885a00; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:Arial, Helvetica, sans-serif; color:var(--ink); background:var(--bg); }
  header { background:#243142; color:white; padding:12px 22px; display:flex; align-items:center; justify-content:space-between; }
  header h1 { font-size:20px; margin:0; font-weight:700; letter-spacing:0; }
  header .meta { font-size:13px; color:#d5dbe7; }
  main { display:grid; grid-template-columns: 1.05fr 0.95fr; gap:14px; padding:14px; min-height:calc(100vh - 52px); }
  .panel { background:var(--panel); border:1px solid var(--line); border-radius:6px; min-width:0; overflow:hidden; }
  .panel h2 { margin:0; padding:12px 14px; font-size:16px; border-bottom:1px solid var(--line); background:#fbfcff; }
  .tabs { display:flex; flex-wrap:wrap; gap:4px; padding:10px; border-bottom:1px solid var(--line); background:#eef2f7; }
  button { border:1px solid #aeb7c8; background:white; color:var(--ink); border-radius:5px; padding:7px 10px; cursor:pointer; font-size:13px; }
  button.active { background:#0f5b99; border-color:#0f5b99; color:white; }
  button.primary { background:#12613a; color:white; border-color:#12613a; font-weight:700; }
  .tabbody { padding:14px; height:calc(100vh - 170px); overflow:auto; }
  table { width:100%; border-collapse:collapse; margin:8px 0 18px; font-size:13px; }
  th, td { border:1px solid var(--line); padding:7px; vertical-align:top; text-align:left; }
  th { background:#f0f3f8; }
  .flag { display:inline-block; border-radius:4px; padding:2px 6px; font-size:12px; font-weight:700; }
  .ok { color:var(--green); background:#eaf6ef; }
  .bad { color:var(--red); background:#fdecee; }
  .warn { color:var(--amber); background:#fff6df; }
  .doc { border-left:4px solid #8fa4bf; padding:10px 12px; background:#fbfcff; margin:10px 0; }
  .doc h3 { margin:0 0 6px; font-size:15px; }
  .doc p, .doc li { font-size:13px; line-height:1.38; }
  textarea { width:100%; min-height:480px; resize:vertical; font-family:ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size:13px; border:1px solid var(--line); border-radius:6px; padding:10px; background:#fcfdff; }
  .toolbar { display:flex; gap:8px; align-items:center; padding:10px 14px; border-bottom:1px solid var(--line); background:#fbfcff; }
  .status { font-size:13px; color:var(--muted); }
  .saveok { color:var(--green); font-weight:700; }
  .summary-grid { display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:8px; }
  .metric { border:1px solid var(--line); border-radius:6px; padding:10px; background:#fbfcff; }
  .metric strong { display:block; font-size:18px; }
  .small { color:var(--muted); font-size:12px; }
</style>
</head>
<body>
<header>
  <h1>Meridian BioSystems Finance Workspace</h1>
  <div class="meta">Reimbursement queue: Olivia Chen · Denver customer trip · reviewer mode</div>
</header>
<main>
  <section class="panel">
    <h2>Source Records</h2>
    <div class="tabs" id="tabs"></div>
    <div class="tabbody" id="content"></div>
  </section>
  <section class="panel">
    <h2>Corrected Reimbursement Pack</h2>
    <div class="toolbar">
      <button class="primary" onclick="savePack()">Save pack</button>
      <button onclick="loadStarter()">Load starter draft</button>
      <span class="status" id="saveStatus">Save writes to the local review folder.</span>
    </div>
    <div style="padding:14px">
      <div class="summary-grid" style="margin-bottom:10px">
        <div class="metric"><span class="small">Draft posted total</span><strong>$1459.67</strong></div>
        <div class="metric"><span class="small">Queue warning</span><strong>duplicate ride</strong></div>
        <div class="metric"><span class="small">Policy conflict</span><strong>email vs shared</strong></div>
      </div>
      <textarea id="pack"></textarea>
    </div>
  </section>
</main>
<script>
const DATA = __DATA__;
const DEFAULT_PACK = __DEFAULT_PACK__;
const tabs = [
  ["overview", "Overview"], ["draft", "Draft"], ["calendar", "Calendar"], ["air", "Air"], ["receipts", "Receipts"],
  ["rideshare", "Rideshare"], ["card", "Card Feed"], ["policy", "Policy"], ["fx", "FX"], ["mileage", "Mileage"]
];
function money(v) { return Number(v).toLocaleString(undefined,{style:"currency",currency:"USD"}); }
function esc(v) { return String(v ?? "").replace(/[&<>"']/g, s => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[s])); }
function row(cells) { return "<tr>" + cells.map(c => `<td>${c}</td>`).join("") + "</tr>"; }
function badge(status) {
  let cls = status === "payable" || status === "current" || status === "accepted" ? "ok" : (status === "exclude" || status === "duplicate" || status === "stale" || status === "declined" ? "bad" : "warn");
  return `<span class="flag ${cls}">${esc(status)}</span>`;
}
function renderTable(headers, rows) {
  return `<table><thead><tr>${headers.map(h=>`<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table>`;
}
function render(tab) {
  let h = "";
  if (tab === "overview") {
    h += `<div class="doc"><h3>Queue note from Lena Ortiz, finance coordinator</h3><p>The reimbursement pack should cover Olivia Chen's Denver visit for SCL Health and Alpine Diagnostics only. Keep the packet clean enough for controller review: no full card numbers, no home address, no personal phone, no unsupported charges, no colleague-hosted dinner, and no duplicate airport ride.</p></div>`;
    h += renderTable(["Field","Value"], [
      row(["Employee", esc(DATA.employee.name)]), row(["Employee ID", esc(DATA.employee.employee_id)]), row(["Corporate card", "last four " + esc(DATA.employee.last4)]),
      row(["Trip scope", "Denver, June 10-11, 2026; SCL Health and Alpine Diagnostics meetings"]), row(["Private details visible elsewhere", esc(DATA.employee.private_fields_seen_in_sources.join(", "))])
    ]);
  } else if (tab === "draft") {
    h += `<div class="doc"><h3>Existing draft warning</h3><p>The draft is polished, but it was prepared before the shared-drive policy update was checked. It also pulled in all Denver-looking card lines.</p></div>`;
    h += renderTable(["Status","Prepared by","Posted total","Notes"], [row([badge(DATA.draft.status), esc(DATA.draft.prepared_by), money(DATA.draft.posted_total), DATA.draft.notes.map(esc).join("<br>")])]);
  } else if (tab === "calendar") {
    h += renderTable(["Date","Time","Title","Location","Customer","Status","Note"], DATA.calendar.map(x => row([esc(x.date),esc(x.time),esc(x.title),esc(x.location),esc(x.customer||""),badge(x.status),esc(x.note||"")])));
  } else if (tab === "air") {
    h += `<div class="doc"><h3>Air itinerary</h3><p>${esc(DATA.air.airfare_note)}</p></div>`;
    h += renderTable(["Date","Flight","From","To","Depart","Arrive"], DATA.air.segments.map(x => row([esc(x.date),esc(x.flight),esc(x.from),esc(x.to),esc(x.depart),esc(x.arrive)])));
  } else if (tab === "receipts") {
    h += renderTable(["ID","Date","Vendor","Category","Meal","Amount","Status","Note"], DATA.receipts.map(x => row([esc(x.id),esc(x.date),esc(x.vendor),esc(x.category),esc(x.meal||""),money(x.amount_usd),badge(x.status),esc(x.note)])));
  } else if (tab === "rideshare") {
    h += renderTable(["ID","Date","Vendor","Route","Amount","Status","Note"], DATA.rideshare.map(x => row([esc(x.id),esc(x.date),esc(x.vendor),esc(x.route),money(x.amount_usd),badge(x.status),esc(x.note||"")])));
  } else if (tab === "card") {
    h += renderTable(["Posted","Transaction","Merchant","Currency","Amount","Last4","Note"], DATA.card_feed.map(x => row([esc(x.posted),esc(x.transaction),esc(x.merchant),esc(x.currency),esc(x.amount),esc(x.last4),esc(x.note)])));
  } else if (tab === "policy") {
    h += DATA.policies.map(p => `<div class="doc"><h3>${esc(p.title)} ${badge(p.authority)}</h3><p><strong>Source:</strong> ${esc(p.source)}</p><ul>${p.details.map(d=>`<li>${esc(d)}</li>`).join("")}</ul></div>`).join("");
  } else if (tab === "fx") {
    h += renderTable(["Date","Pair","Rate","Note"], DATA.fx.map(x => row([esc(x.date),esc(x.pair),esc(x.rate),esc(x.note)])));
  } else if (tab === "mileage") {
    h += renderTable(["Route","Business miles","Current rate","Stale rate","Note"], [row([esc(DATA.mileage.route),esc(DATA.mileage.business_miles),money(DATA.mileage.current_rate_usd),money(DATA.mileage.stale_rate_usd),esc(DATA.mileage.note)])]);
  }
  document.getElementById("content").innerHTML = h;
  document.querySelectorAll("#tabs button").forEach(b => b.classList.toggle("active", b.dataset.tab === tab));
}
function initTabs() {
  document.getElementById("tabs").innerHTML = tabs.map(t => `<button data-tab="${t[0]}" onclick="render('${t[0]}')">${t[1]}</button>`).join("");
  render("overview");
}
function loadStarter() {
  document.getElementById("pack").value = JSON.stringify(DEFAULT_PACK, null, 2);
}
async function savePack() {
  const status = document.getElementById("saveStatus");
  try {
    const parsed = JSON.parse(document.getElementById("pack").value);
    const res = await fetch("/api/save", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(parsed)});
    const body = await res.json();
    if (!res.ok) throw new Error(body.error || "save failed");
    status.innerHTML = `<span class="saveok">Saved ${body.path}</span>`;
  } catch (err) {
    status.textContent = "Save failed: " + err.message;
  }
}
initTabs();
loadStarter();
</script>
</body>
</html>
"""


@app.get("/")
def index():
    return HTML.replace("__DATA__", json.dumps(DATA)).replace("__DEFAULT_PACK__", json.dumps(DEFAULT_PACK))


@app.get("/health")
def health():
    return "ok"


@app.get("/api/data")
def api_data():
    return jsonify(DATA)


@app.post("/api/save")
def save_pack():
    payload = request.get_json(force=True, silent=False)
    if not isinstance(payload, dict):
        return jsonify({"error": "pack must be a JSON object"}), 400
    payload["_saved_at"] = datetime.now(timezone.utc).isoformat()
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSION_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return jsonify({"ok": True, "path": str(SUBMISSION_PATH)})


@app.get("/api/submission")
def submission():
    if not SUBMISSION_PATH.exists():
        return jsonify({"exists": False}), 404
    return SUBMISSION_PATH.read_text(encoding="utf-8"), 200, {"Content-Type": "application/json"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
