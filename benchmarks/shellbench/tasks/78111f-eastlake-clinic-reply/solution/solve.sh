#!/bin/bash
set -euo pipefail
mkdir -p /app/output
cat > /app/output/final_note.md <<'ORACLE_OUTPUT_EOF'
# Friday Eastlake PT move

Recommended request: ask Eastlake Sports Medicine scheduling for Friday, July 10 at 11:35 AM with Maja Nouri, DPT. Use 10:50 AM as the backup. Keep the 4:30 PM appointment until Eastlake confirms the replacement.

Acceptable times:
- 11:35 AM: clears the 9:55-10:25 mandatory Teams block, ignores the released 11:00 deposition-prep hold, and leaves time before the 1:30 PM filing review.
- 10:50 AM: also clears the mandatory Teams block and the released 11:00 hold; it is tighter than 11:35 but still before the 1:30 PM filing review.

Options ruled out:
- 8:40 AM: Mae drop-off runs 7:45-8:05, the drive from Lakeview to Eastlake is about 22 minutes, and the clinic asks arrival 10 minutes early, so this is not reliable.
- 9:30 AM: conflicts with the mandatory 9:55-10:25 witness-order Teams prep once the appointment length and arrival time are considered.
- Any afternoon slot, including the older 2:15 or 3:05 possibilities: the newest Eastlake message says Friday cancellations are morning only, and the 1:30-4:45 filing review may run late before Mae pickup at 4:55.
- 12:30 or 5:15 with Maya Noori: those are for a different wellness provider, not Daniel's Maja Nouri, DPT physical therapy visit.

Clinic draft:

Subject: Friday PT reschedule

Hi Leila,

Could you please try moving my Friday, July 10 physical therapy appointment with Maja Nouri, DPT to 11:35 AM? If that is no longer available, 10:50 AM would also work. Please keep my current 4:30 PM appointment unless you can confirm one of those morning times.

Thanks,
Daniel

Evidence basis:
- Morning-only pivot: Inbox/Eastlake Sports Medicine newest cancellation update.eml, which is newer than Inbox/Eastlake Sports Medicine prior reminder older afternoon slots.eml and limits Friday moves to 8:40, 9:30, 10:50, or 11:35 AM.
- Mandatory prep and privacy boundary: Notes/Teams hearing prep summary.log, where Rana makes the 9:55-10:25 witness-order block mandatory while Priya says the 8:30 doc pass is optional, and Inbox/Mercer Vale filing review update.eml.
- Released 11:00 hold: Inbox/Mercer Vale filing review update.eml supersedes Inbox/Mercer Vale prior deposition prep hold.eml and Calendar/shared firm calendar old copy.ics.
- Family and travel constraints: Notes/Mae pickup note from Sana.txt, Notes/Friday travel estimates note.txt, and Calendar/Daniel Cho Google Calendar export.ics.
- Correct clinician identity: Notes/contacts Daniel medical and work notes.txt and Inbox/Eastlake Sports Medicine wrong therapist note.eml.
ORACLE_OUTPUT_EOF
