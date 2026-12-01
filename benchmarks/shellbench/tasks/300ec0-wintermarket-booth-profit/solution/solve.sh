#!/usr/bin/env bash
set -euo pipefail
mkdir -p /app/output
python3 - <<'PY'
import csv, json, os
from pathlib import Path

base = Path(os.environ.get('DATA_ROOT', '/app/data'))
booths = list(csv.DictReader((base/'signups/booth_signup_current_report.csv').open()))
payments = {}
for r in csv.DictReader((base/'payments/settlement_payment_ledger.tsv').open(), delimiter='\t'):
    payments[r['vendor']] = float(r['amount_usd'] or 0)
refunds = {}
for r in csv.DictReader((base/'refunds/refund_export_current_report.csv').open()):
    refunds[r['vendor']] = refunds.get(r['vendor'], 0.0) + float(r['amount_usd'] or 0)
sponsor = json.loads((base/'payments/sponsor_payment_statement.json').read_text())
security = sum(float(r['hours']) * float(r['rate_usd']) for r in csv.DictReader((base/'security/security_overtime_signed_statement.tsv').open(), delimiter='\t'))
cleaning = 420.00
permit = 90.00
chargeable = [b for b in booths if b['main_hall'] == 'Y' and b['occupancy_state'] == 'occupied_close']
shared = round((security + cleaning) / len(chargeable), 2)
shared_total = round(shared * len(chargeable), 2)
fee_total = sum(float(b['final_booth_fee_usd']) + float(b['final_electric_usd']) for b in booths)
profit = round(fee_total + shared_total - security - cleaning - permit, 2)

excluded = []
balances = []
for b in sorted(booths, key=lambda x: x['final_booth']):
    vendor = b['vendor']
    fee = float(b['final_booth_fee_usd'])
    electric = float(b['final_electric_usd'])
    is_chargeable = b in chargeable
    sponsor_credit = sponsor['amount_usd'] if vendor == sponsor['beneficiary_vendor'] else 0.0
    balance = round(fee + electric + (shared if is_chargeable else 0.0) - payments.get(vendor, 0.0) - sponsor_credit + refunds.get(vendor, 0.0), 2)
    if balance > 0:
        status = 'collect'
    elif balance < 0:
        status = 'refund_due'
    else:
        status = 'closed'
    balances.append({'final_booth': b['final_booth'], 'vendor': vendor, 'balance_usd': balance, 'status': status})
    if not is_chargeable:
        reason = {
            'released_before_setup': 'released before setup',
            'moved_from_main': 'cart row after approved move',
            'occupied_close': {
                'cart': 'cart row',
                'charity_cart': 'approved charity cart',
                'porch': 'porch space',
                'sponsor_table': 'sponsor alcove table',
            }.get(b['space_type'], 'not occupied main hall'),
        }.get(b['occupancy_state'], 'not occupied main hall')
        excluded.append({'final_booth': b['final_booth'], 'vendor': vendor, 'reason': reason})

manual = [
    {'vendor': b['vendor'], 'final_booth': b['final_booth'], 'reason': 'unpaid occupied main hall booth; shared charges retained'}
    for b in sorted(chargeable, key=lambda x: x['final_booth'])
    if payments.get(b['vendor'], 0.0) == 0.0
]
out = {
    'event': 'Winter Market',
    'event_date': '2026-12-13',
    'event_profit_usd': profit,
    'shared_charge_per_booth_usd': shared,
    'chargeable_shared_booth_count': len(chargeable),
    'booth_balances': balances,
    'excluded_from_shared_charges': excluded,
    'manual_review': manual,
    'evidence_basis': [
        'Sponsor credit pivot: environment/data/payments/sponsor_payment_statement.json and environment/data/payments/sponsor_credit_approval.eml limit Town Bank credit to Blue Kettle Tea main hall booth fee only.',
        'Charity weekend pivot: environment/data/approvals/mia_charity_weekend_approval.eml and environment/data/approvals/dan_charity_fee_approval.eml supersede environment/data/calendar/charity_weekend_filing.ics and confirm C13 for Dec 13.',
        'Shared charge pivot: environment/data/floor/final_floor_decision_signed.txt, environment/data/security/security_overtime_signed_statement.tsv, and environment/data/cleaning/cleaning_invoice_main_hall_statement.html set the nine chargeable main hall booths and costs.'
    ]
}
output_root = Path(os.environ.get('OUTPUT_ROOT', '/app/output'))
output_root.mkdir(parents=True, exist_ok=True)
(output_root/'winter_market_settlement.json').write_text(json.dumps(out, indent=2, sort_keys=False) + '\n')
PY
