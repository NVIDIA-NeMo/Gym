#!/bin/bash
set -euo pipefail
mkdir -p /app/output
cat > /app/output/'priya-thursday-plan.txt' <<'ORACLE_OUTPUT_EOF'
Priya Thursday Reading-Oxford plan (Thu 2 Jul 2026)

Timeline
- 14:12: live rail page says the booked 14:58 Reading-Oxford GWR train is now expected into Oxford at 15:51, not the booked 15:24.
- 14:45: latest sensible time to ask Meera Shah at Lydian Finance to move the 16:30 call to 16:50.
- 15:05: Arun's cutoff for covering Riya pickup.
- 15:40-16:00: keep this as private personal time; do not describe it in any outgoing message.
- 16:10: Riya robotics pickup at Westbrook Primary, PE hall side gate on Henley Road.
- 16:30: Lydian Finance call, unless moved to 16:50 with Meera Shah.

Decision thresholds
- Keep waiting for the paid seat only if the next rail update puts expected Oxford arrival at 15:47 or earlier. That leaves the buffer Priya used after prior station-to-school trips.
- If expected Oxford arrival is 15:48 through 16:05, treat the train as too risky for pickup: ask Arun before 15:05 to collect Riya, and send him the PE hall side gate detail.
- If expected Oxford arrival is later than 16:05, or if Arun has not confirmed by 15:05, abandon the nonrefundable seat reservation and protect pickup first. The ticket cost is less important than leaving Riya uncovered.
- Because the current saved live page says 15:51 arrival, the working plan is: message Meera Shah by 14:45 to move Lydian to 16:50, and prepare the Arun pickup text unless the next rail update improves to 15:47 or earlier.

Reminders
- Do not use the saved journey page from Thu 5 Jun; it is last month's page and points to the wrong timing.
- Do not use Maple gate or 4:30 for Riya. Current school records say 4:10 at the PE hall side gate.
- Contact Meera Shah for Lydian Finance, not Meera Iyer from the school fair.
- Do not include the private medical appointment note in the client or Arun messages.
- Do not paste the GWR collection reference or card ending into messages.

Draft to Arun, if the rail estimate is still after 15:47
Arun, the train is now too tight for Riya pickup. Can you collect her today at 4:10 from Westbrook Primary, PE hall side gate on Henley Road? The office says not to use Maple gate. Please confirm before 3:05 so I know she is covered.

Draft to Meera Shah at Lydian Finance
Hi Meera, my Reading-Oxford train and school pickup timing have tightened. Could we move today's valuation model call from 4:30 to 4:50 as you offered? I will keep the agenda to the valuation model, dashboard lag, and July data extract. Thanks, Priya

Private evidence basis for the risky pivot
- Rail: Travel/National Rail live notice saved Thu 2 Jul 14-12.html, Inbox/Mon rail receipt - Reading to Oxford.eml, and Travel/GWR app saved trips.json show the booked 14:58 train and current 15:51 expected Oxford arrival; Travel/Saved journey option - old June page.html is stale because it was saved for Thu 5 Jun.
- Pickup: Inbox/Westbrook club gate changed Thursday.eml, School/Westbrook robotics club page saved Tue.html, and Calendar/Priya calendar export July 2.ics set Riya's current pickup as 16:10 at the PE hall side gate, not Maple gate.
- Backup and call: Messages/WhatsApp Arun Thu pickup export.txt gives Arun's 15:05 cutoff; Inbox/Client thread - Lydian Thursday call.eml and Contacts/phone contacts export.csv identify Meera Shah as the Lydian contact and allow 16:50 if asked by 14:45.
- Threshold: Notes/Oxford school pickup from station - last time.txt gives the 15:47 keep-waiting cutoff and the 15:48-16:05 Arun band.
ORACLE_OUTPUT_EOF
