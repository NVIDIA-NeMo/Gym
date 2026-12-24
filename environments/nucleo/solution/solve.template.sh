#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The oracle of `gym dataset validate`: ships the target's reference structure as all five models of the expert bundle,
# which the verifier must score at TM 1. The agent image holds no reference structure by design (the run is blind), so
# the file is fetched from the pinned Nucleo commit and checked against the sha256 that the task table pins: the oracle
# needs network access, which a real run (it may research on the web) has too. A reference that ships as mmCIF is
# written as PDB, the format of the bundle; the image's own gemmi does it.
#
# NUCLEO_ORACLE_BASE_URL, NUCLEO_ORACLE_BUNDLE and NUCLEO_ORACLE_RETRY_SECONDS exist for the unit tests; a validation
# run sets none of them.
set -euo pipefail

python - <<'PY'
import hashlib
import os
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

BASE_URL = os.environ.get(
    "NUCLEO_ORACLE_BASE_URL", "https://raw.githubusercontent.com/RNA-Structure-AI-HHMI/nucleo/{{ nucleo_commit }}"
)
REFERENCE_PATH = "{{ reference_path }}"
REFERENCE_SHA256 = "{{ reference_sha256 }}"
EXPERT = Path(os.environ.get("NUCLEO_ORACLE_BUNDLE", "/workspace/run/bundle")) / "expert"
RETRY_SECONDS = float(os.environ.get("NUCLEO_ORACLE_RETRY_SECONDS", "3"))


def fetch(url, attempts=5):
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        except OSError as error:
            print(f"fetch {url}: attempt {attempt} of {attempts}: {error}", file=sys.stderr)
            if attempt == attempts:
                raise
            time.sleep(RETRY_SECONDS * attempt)


data = fetch(f"{BASE_URL}/{REFERENCE_PATH}")
found = hashlib.sha256(data).hexdigest()
if found != REFERENCE_SHA256:
    sys.exit(f"{REFERENCE_PATH} has sha256 {found}, the task pins {REFERENCE_SHA256}")

EXPERT.mkdir(parents=True, exist_ok=True)
first = EXPERT / "rank_01.pdb"
if REFERENCE_PATH.endswith(".pdb"):
    first.write_bytes(data)
else:
    import gemmi

    with tempfile.TemporaryDirectory() as scratch:
        source = Path(scratch) / Path(REFERENCE_PATH).name
        source.write_bytes(data)
        structure = gemmi.read_structure(str(source))
        structure.setup_entities()
        structure.write_pdb(str(first))
for rank in range(2, 6):
    shutil.copyfile(first, EXPERT / f"rank_{rank:02d}.pdb")
print(f"wrote five copies of {REFERENCE_PATH} to {EXPERT}")
PY
