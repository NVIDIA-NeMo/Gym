# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prepare a versioned directory for upload to the shared S3 TestData prefix.

Run with IFBench's dependencies installed. This command writes local files only.
"""

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import defusedxml.ElementTree  # noqa: F401
import regex  # noqa: F401


import nltk  # isort: skip


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.ci.check_test_data import SACREBLEU_MODEL, check_sacrebleu_model, check_test_data  # noqa: E402

from resources_servers.ifbench.setup_ifbench import IFBENCH_COMMIT, IFBENCH_REPO, NLTK_RESOURCES  # noqa: E402


EXTRA_NLTK_RESOURCES = {"wordnet": "corpora/wordnet"}


def main() -> None:
    """Seed source, language resources, and a checksum-verified local tokenizer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sacrebleu-model", type=Path, required=True, help="Previously downloaded FLORES-200 model")
    args = parser.parse_args()
    check_sacrebleu_model(args.sacrebleu_model)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    source = root / "ifbench" / IFBENCH_COMMIT
    if source.exists():
        parser.error(f"refusing to overwrite existing IFBench source: {source}")
    source.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--quiet", IFBENCH_REPO, str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "checkout", "--quiet", IFBENCH_COMMIT], check=True)
    shutil.rmtree(source / ".git")
    (source / "REVISION").write_text(IFBENCH_COMMIT + "\n")
    data = root / "nltk_data"
    data.mkdir(exist_ok=True)
    nltk.data.path[:] = [str(data)]
    for kind, resource in (NLTK_RESOURCES | EXTRA_NLTK_RESOURCES).items():
        nltk.download(kind, download_dir=str(data), quiet=True, raise_on_error=True)
        nltk.data.find(resource)
    model = root / SACREBLEU_MODEL
    model.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.sacrebleu_model, model)
    manifest = root / "SHA256SUMS"
    files = sorted(path for path in root.rglob("*") if path.is_file() and path != manifest)
    checksums = []
    for path in files:
        with path.open("rb") as stream:
            checksums.append(f"{hashlib.file_digest(stream, 'sha256').hexdigest()}  {path.relative_to(root)}\n")
    manifest.write_text("".join(checksums))
    check_test_data(root)
    print(f"Prepared {len(files)} files in {root}; upload SHA256SUMS last after the data files.")


if __name__ == "__main__":
    main()
