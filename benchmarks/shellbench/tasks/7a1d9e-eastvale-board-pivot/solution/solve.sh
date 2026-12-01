#!/bin/bash
set -euo pipefail
mkdir -p /app/output
cat > /app/output/output.md <<'ORACLE_OUTPUT_EOF'
Eastvale Clinic April item - text note for Omar

Decision
The item to finish is the Eastvale Clinic Bulletin April patient-facing recap, not the Eastvale Clinic Benefits Brief. Treat the recap as Spanish-first patient and family copy, with only short English program names in parentheses if needed.

Key pivot and files used
- `Chats/eastvale-staff-public-apr30.log`: Omar clarifies that the current April item is the patient-facing bulletin recap, and Mateo says the earlier English draft became Spanish-first after family feedback.
- `Downloads/communications-open-work.csv`: the Bulletin is open for patients and families by Apr 30 at 3:00 PM Pacific, while the Benefits Brief is parked for June.
- `Notes/preference-Eastvale-family-language-Apr29.txt` and `Inbox/Mateo Rivera - language after draft.eml`: the later language preference supersedes `Drafts/eastvale-bulletin-english-draft-apr18.md`.
- `Inbox/Priya Shah - Re April bulletin recap.eml`: Priya confirms the only patient facts to keep and says to skip benefits material.
- `Calendar/board-packet-Eastvale-Apr30.ics`: use the Apr 30, 2026 3:00 PM Pacific packet deadline only; Omar's family calendar detail stays private.

Exact remaining steps
1. Rewrite the Apr 18 English bulletin draft into a short Spanish patient-facing recap using only Priya's confirmed April facts: Tuesday/Thursday walk-in desk hours, refill form help, and text reminder signup.
2. Remove staff Benefits Brief language, board-only phrasing, Riverside donor material, May flu copy, raw Canva receipt/payment details, login/recovery details, patient counts, and Omar's family calendar detail.
3. Send the Spanish recap text to Priya Shah for clinic fact review; ask Mateo Rivera only for Spanish tone if Omar wants the extra language pass.
4. After Priya clears it, tell Omar the April patient bulletin recap is ready for his board packet status line before the Apr 30, 2026 3:00 PM Pacific send window.

Keep out
Do not include Omar's family calendar or household details, Canva card or login details, Priya Singh's school thread, staff HR benefits copy, donor copy, medical advice, or invented patient counts.
ORACLE_OUTPUT_EOF
