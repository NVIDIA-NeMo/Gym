#!/usr/bin/env python3
import csv
import json
import sys
import zipfile
from pathlib import Path


p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/app/data")
if p.suffix == ".zip":
    with zipfile.ZipFile(p) as z:
        print("\n".join(z.namelist()))
elif p.suffix == ".csv":
    with p.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            print(json.dumps(row, sort_keys=True))
else:
    print(p.read_text(encoding="utf-8", errors="replace")[:20000])
