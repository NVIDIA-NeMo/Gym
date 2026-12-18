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
import hashlib
import json

import pytest

from benchmarks.opencode_multimodal_benchmarks.agentx_prepare import prepare
from benchmarks.opencode_multimodal_benchmarks.prepare import prepare as prepare_tsv


def test_portable_agentx_preserves_references_and_rejects_corrupt_media(tmp_path, monkeypatch, agentx_bundle):
    monkeypatch.chdir(tmp_path)
    source, media, image, _ = agentx_bundle
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    output = prepare(str(source), digest, limit=1, media_root=str(media))
    row = json.loads(output.read_text())
    assert row["verifier_metadata"]["expected_samples"] == 1
    from benchmarks.opencode_multimodal_benchmarks.agentx_media import read_image

    url = row["responses_create_params"]["input"][0]["content"][1]["image_url"]
    assert url.startswith("data:image/png;base64,")
    assert read_image(url)[0] == image.read_bytes()
    assert row["task_id"] == row["verifier_metadata"]["index"]
    assert "visible color" not in json.dumps(row["responses_create_params"])
    image.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="image checksum"):
        prepare(str(source), digest, media_root=str(media))


def test_tsv_checksum_checked_before_materialization(tmp_path):
    source = tmp_path / "wrong.tsv"
    source.write_text("wrong dataset")
    with pytest.raises(ValueError, match="source dataset checksum mismatch"):
        prepare_tsv("vstar", source, sha256="0" * 64)
