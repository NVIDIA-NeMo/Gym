# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise pinned image ground truth and original task exception handling."""

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

from responses_api_agents.saas_bench_agent.verifier_compat import repaired_source


@pytest.fixture
def runtime(monkeypatch):
    root = Path(__file__).parents[1] / "benchmark_v11"
    saved = {k: v for k, v in sys.modules.items() if k == "saas_bench" or k.startswith("saas_bench.")}
    for name in saved:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(root))
    import saas_bench.verifier_pristine as pristine
    import saas_bench.verify_runner as runner

    yield pristine, runner
    for name in list(sys.modules):
        if name == "saas_bench" or name.startswith("saas_bench."):
            sys.modules.pop(name)
    sys.modules.update(saved)


@pytest.fixture
def admitted(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    image = images / "code-server-bundle.sqsh"
    image.write_bytes(b"full-checksum-admitted-image")
    spec = {
        "sqsh": image.name,
        "bytes": image.stat().st_size,
        "sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
        "image_id": "fixture-image-id",
        "tags": ["code-server-bundle:latest"],
    }
    image_map = images / "image-map.json"
    image_map.write_text(json.dumps({"benchmark_version": "v1.1", "images": [spec]}))
    binding = {
        "image_dir": str(images),
        "image_map_sha256": hashlib.sha256(image_map.read_bytes()).hexdigest(),
        "image_mtime_ns": {image.name: image.stat().st_mtime_ns},
        "pristine_verifier_images": [image.name],
    }
    manifest = tmp_path / "environment.json"
    manifest.write_text(json.dumps(binding))
    monkeypatch.setenv("SAAS_ENROOT_IMAGE_DIR", str(images))
    monkeypatch.setenv("SAAS_VERIFIER_ENVIRONMENT_MANIFEST", str(manifest))
    monkeypatch.setenv("SAAS_VERIFIER_RUNTIME_FAILURES", str(tmp_path / "faults.jsonl"))
    state = tmp_path / "state"
    state.mkdir()
    (state / "fixture.image.json").write_text(json.dumps({"image_id": spec["image_id"], "sqsh": image.name}))
    monkeypatch.setenv("SAAS_ENROOT_STATE_DIR", str(state))
    return image, tmp_path / "faults.jsonl", image_map


def test_pristine_inspection_uses_full_checksum_admission(runtime, admitted):
    pristine, _ = runtime
    image, _, _ = admitted
    assert pristine.container_image("fixture") == "fixture-image-id"
    spec = pristine.image_spec("fixture-image-id")
    assert spec["resolved_sqsh"] == str(image)
    assert spec["allow_pristine_verification"] is True
    with pytest.raises(ValueError, match="outside the pinned release"):
        pristine.image_spec("unregistered-image")


@pytest.mark.parametrize("mutation", ["mtime", "map"])
def test_pristine_drift_records_fault_even_if_task_catches_exception(runtime, admitted, mutation):
    pristine, _ = runtime
    image, faults, image_map = admitted
    if mutation == "mtime":
        os.utime(image, ns=(image.stat().st_atime_ns, image.stat().st_mtime_ns + 1000000000))
    else:
        image_map.write_text(image_map.read_text() + " ")
    with pytest.raises(ValueError):
        pristine.image_spec("fixture-image-id")
    assert json.loads(faults.read_text())["reason"] == "pristine_image_admission_failed"


def test_missing_table_is_gradeable_only_with_confirmed_failed_existence_check(runtime):
    _, runner = runtime
    output = "[FAIL] (1pt) 2. Table 'Frontend Components' exists  (found 0 tables)\n[FAIL] (1pt) 18. Field schema  (exception: table 'Frontend Components' not found)\nSCORE: 0.000  PASS: False  (0/2)\n"
    result = runner._parse_verify_output(output)
    assert result["score"] == 0 and not result["errors"]
    assert runner._parse_verify_output(output.replace("found 0 tables", "database connection failed"))["errors"]
    assert runner._parse_verify_output(
        output.replace("exception: table 'Frontend Components' not found", "exception: psql connection failed")
    )["errors"]


def test_unaudited_healthcare_verifier_is_rejected(tmp_path):
    target = tmp_path / "healthcare_045/verify.py"
    target.parent.mkdir()
    target.write_text("raise RuntimeError('untrusted replacement')")
    with pytest.raises(ValueError, match="audited compatibility repair"):
        repaired_source(target)


def test_original_healthcare_missing_outputs_complete_all_checks(capsys, monkeypatch):
    data = os.environ.get("SAAS_V11_TEST_TASK_DATA")
    if not data:
        pytest.skip("Original externally supplied task data is required")
    target = Path(data) / "tasks/uni-m/Healthcare/healthcare_045/verify.py"
    for key in [
        "OPNFORM_PORT",
        "OPNFORM_CONTAINER",
        "OPENEMR_PORT",
        "OPENEMR_CONTAINER",
        "OPENEMR_DB_CONTAINER",
        "ONLYOFFICE_PORT",
        "ONLYOFFICE_CONTAINER",
        "ONLYOFFICE_DB_CONTAINER",
    ]:
        monkeypatch.setenv(key, "fixture")
    before = target.read_bytes()
    source = repaired_source(target)
    namespace = {"__name__": "qualified_verifier", "__file__": str(target)}
    exec(compile(source, str(target), "exec"), namespace)
    namespace["docker_exec"] = lambda *args, **kwargs: (0, "", "")
    assert namespace["_exc_detail"](RuntimeError("database unavailable")) == "exception: database unavailable"
    with pytest.raises(SystemExit) as stop:
        namespace["main"]()
    assert stop.value.code == 1
    output = capsys.readouterr().err
    assert output.count("SCORE:") == 1
    assert "13. OnlyOffice: quality metrics" in output
    assert "exception:" not in output
    assert "PASS: False" in output
    assert target.read_bytes() == before
