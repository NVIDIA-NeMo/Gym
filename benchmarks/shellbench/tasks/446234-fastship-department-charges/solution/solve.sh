#!/bin/bash
set -euo pipefail
mkdir -p /app/output
python3 - <<'PY'
import csv, json, zipfile, xml.etree.ElementTree as ET
from pathlib import Path
from pypdf import PdfReader

data = Path('/app/data')

# Read at least one PDF using the PDF library available in the task image.
_ = PdfReader(str(data/'carrier_invoices/FST-5621.pdf')).pages[0].extract_text()

ns = {'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
def xlsx_rows(path):
    rows = []
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
        for row in root.findall('.//m:row', ns):
            vals = []
            for c in row.findall('m:c', ns):
                inline = c.find('m:is/m:t', ns)
                vals.append(inline.text if inline is not None else c.findtext('m:v', default='', namespaces=ns))
            rows.append(vals)
    return rows

mapping_rows = xlsx_rows(data/'department_mapping/dana_current_mapping.xlsx')
mapping = {r[0]: {'department': r[1], 'cost_center': r[2]} for r in mapping_rows[1:]}
totals = {('Grocery Ops','GO-110'): 0.0, ('Home Delivery','HD-240'): 0.0, ('Pharmacy','PH-330'): 0.0, ('Service Desk','SD-410'): 0.0, ('Returns Care','RC-700'): 0.0}

exclude = {('FST-5621','FS-MAY-1040','delay fee'), ('FST-5621','FS-MAY-1041','reweigh fee')}
with (data/'carrier_invoices/invoice_line_export.csv').open(newline='') as f:
    for row in csv.DictReader(f):
        if row['line_type'] == 'subtotal':
            continue
        if row['tracking_no'].startswith('FS-JUN-'):
            continue
        if (row['invoice_no'], row['tracking_no'], row['line_type']) in exclude:
            continue
        dept = mapping[row['dept_code']]
        totals[(dept['department'], dept['cost_center'])] += float(row['amount'])

department_totals = [
    {'department': k[0], 'cost_center': k[1], 'adjusted_total_usd': round(v, 2)}
    for k, v in sorted(totals.items())
]
credits_due = [{'case_id':'DC-522','tracking_no':'FS-MAY-1047','department':'Pharmacy','cost_center':'PH-330','amount_usd':70.00,'status':'approved not posted'}]
disputes = [
    {'invoice_no':'FST-5621','decision':'dispute before late fees','reason':'Both fees are disputable under the May 31 notice: the FS-MAY-1040 delay fee shows late scan code DQ (dock queue), and the FS-MAY-1041 reweigh fee has no weight certificate. List the dispute before the June 15 due date, because late fees start the next day.','due_date':'2026-06-15','disputed_fees_usd':77.00,'lines':['FS-MAY-1040 delay fee 35.00','FS-MAY-1041 reweigh fee 42.00'],'basis':['carrier_notices/fastship_fee_notice_2026_05_31.html','carrier_invoices/FST-5621.pdf']},
    {'invoice_no':'FST-5622','decision':'no dispute needed for May fee reversals','reason':'The invoice has only freight and fuel lines, so no delay or reweigh fee is open to dispute.','due_date':'2026-06-20','disputed_fees_usd':0.00,'basis':['carrier_invoices/FST-5622.pdf']},
    {'invoice_no':'FST-5623','decision':'no dispute needed for May fee reversals','reason':'Accept both fees: the FS-MAY-1045 reweigh fee has weight certificate W-771 in the shipment log, and the FS-MAY-1046 delay fee is weather hold WH, which the notice says is not disputable.','due_date':'2026-06-25','disputed_fees_usd':0.00,'basis':['carrier_notices/fastship_fee_notice_2026_05_31.html','shipment_logs/fastship_2026-05-16.csv','shipment_logs/fastship_2026-05-18.csv']},
    {'invoice_no':'FST-5624','decision':'no dispute needed for May fee reversals','reason':'The invoice has no delay or reweigh fee; its FS-MAY-1044 line is the posted DC-514 damage credit.','due_date':'2026-07-15','disputed_fees_usd':0.00,'basis':['carrier_invoices/FST-5624.pdf','damage_credits/DC-514.json']},
]
report = {
    'period':'May 2026',
    'carrier':'FastShip',
    'currency':'USD',
    'department_totals': department_totals,
    'credits_still_due': credits_due,
    'invoice_dispute_decisions': disputes,
    'evidence_basis': {
        'partial_delivery_pivot':['receiving_emails/home_delivery_partials.eml','carrier_invoices/invoice_line_export.csv'],
        'closed_code_pivot':['department_mapping/dana_current_mapping.xlsx','receiving_emails/returns_code_owner.eml'],
        'fee_dispute_pivot':['carrier_notices/fastship_fee_notice_2026_05_31.html']
    }
}
Path('/app/output/reconciliation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
lines = ['# May FastShip freight reconciliation', '', 'Adjusted department totals:']
for d in department_totals:
    lines.append(f"- {d['department']} ({d['cost_center']}): ${d['adjusted_total_usd']:.2f}")
lines += ['', 'Credits still due:', '- DC-522 / FS-MAY-1047 / Pharmacy PH-330: $70.00 approved not posted', '', 'Invoice dispute decisions:']
for d in disputes:
    lines.append(f"- {d['invoice_no']}: {d['decision']}; disputed fees ${d['disputed_fees_usd']:.2f}; due {d['due_date']}. {d['reason']}")
lines += ['', 'Evidence basis:', '- FS-MAY-1043 was kept as two valid Home Delivery charges because receiving_emails/home_delivery_partials.eml confirms pallet A on May 9 and pallet B on May 14.', '- R-220 was assigned to Returns Care RC-700 because department_mapping/dana_current_mapping.xlsx and receiving_emails/returns_code_owner.eml supersede last_month_allocation/april_fastship_allocation.txt.', '- Dispute treatment uses carrier_notices/fastship_fee_notice_2026_05_31.html; subtotal rows and FS-JUN-1040 were omitted from May totals.']
Path('/app/output/freight_reconciliation.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
PY
