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
"""Reject stale/cross-allocation SQL bindings and isolate verifier routing."""

import importlib.util
import json
import os
from pathlib import Path

import pytest


@pytest.fixture
def sidecar(tmp_path, monkeypatch):
    source = Path(__file__).parents[1] / "benchmark_v11/saas_bench/elabel_sidecar.py"
    spec = importlib.util.spec_from_file_location("elabel_binding", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path / "state.json"
    value = {
        "active": True,
        "job_id": "123",
        "owner_pid": os.getpid(),
        "vm_pid": os.getpid(),
        "sql_port": 12345,
        "admin_password": "fixture-admin",
        "sql_password": "fixture-sql",
        "database_container": "owned_sql",
        "docker_client": "/bin/true",
        "docker_socket": "/tmp/owned.sock",
        "docker_config": str(tmp_path),
    }
    path.write_text(json.dumps(value))
    path.chmod(0o600)
    monkeypatch.setenv("SAAS_ELABEL_HYBRID_STATE", str(path))
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    return module, path, value


@pytest.mark.parametrize("fault", ["permissions", "allocation", "stopped", "dead_process"])
def test_stale_or_public_state_rejected(sidecar, fault):
    module, path, value = sidecar
    if fault == "permissions":
        path.chmod(0o644)
    else:
        if fault == "allocation":
            value["job_id"] = "different"
        elif fault == "stopped":
            value["active"] = False
        else:
            value["vm_pid"] = 2147483647
        path.write_text(json.dumps(value))
    with pytest.raises((ValueError, ProcessLookupError)):
        module.state()


def test_original_credentials_and_owned_sql_routing(sidecar, monkeypatch):
    module, _, _ = sidecar
    monkeypatch.setenv("DOCKER_CONTEXT", "unrelated")
    env = module.application_environment()
    assert "Server=127.0.0.1,1433;Database=elabel" in env["ConnectionStrings__DefaultConnection"]
    assert env["ELABEL_ADMIN_PASSWORD"] == "fixture-admin"
    command, routed = module.verifier_command(["exec", "-e", "A=B", "owned_sql", "sqlcmd"])
    assert command == ["/bin/true", "exec", "-e", "A=B", "owned_sql", "sqlcmd"]
    assert routed["DOCKER_HOST"] == "unix:///tmp/owned.sock" and "DOCKER_CONTEXT" not in routed
    assert module.verifier_command(["exec", "companion_app", "psql"]) is None
    assert module.verifier_command(["cp", "owned_sql:/data", "/tmp/copy"])
    with pytest.raises(ValueError, match="ownership"):
        module.verifier_command(["cp", "owned_sql:/data", "another:/data"])


def test_relay_is_private_and_targets_only_the_owned_sql_port(sidecar, tmp_path):
    module, _, _ = sidecar
    host, guest = module.relay_commands(123, tmp_path / "sql.sock")
    assert host[-1] == "TCP:127.0.0.1:12345"
    assert "mode=0600" in host[1]
    assert guest[:6] == ["nsenter", "-t", "123", "-U", "--preserve-credentials", "-n"]
    assert "TCP-LISTEN:1433,bind=127.0.0.1,reuseaddr,fork" in guest
    assert guest[-1] == "UNIX-CONNECT:" + str(tmp_path / "sql.sock")


def test_grader_database_override_survives_default_site_mapping(sidecar, monkeypatch):
    module, _, _ = sidecar
    import sys

    release = Path(__file__).parents[1] / "benchmark_v11"
    monkeypatch.syspath_prepend(str(release))
    monkeypatch.setitem(sys.modules, "saas_bench.elabel_sidecar", module)
    spec = importlib.util.spec_from_file_location("elabel_verifier", release / "saas_bench/verify_runner.py")
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    monkeypatch.setattr(verifier, "normalize_judge_env", lambda env: None)
    env = verifier.build_verify_env(
        {"meta": {"meta_data": {"sites": ["e-label", "farmos"]}}}, 0, {"e-label": 30017, "farmos": 30016}, "localhost"
    )
    assert env["E_LABEL_DB_CONTAINER"] == "owned_sql"
    assert env["E_LABEL_CONTAINER"] != "owned_sql"
    command, _ = module.verifier_command(["exec", env["E_LABEL_DB_CONTAINER"], "sqlcmd"])
    assert command[-2:] == ["owned_sql", "sqlcmd"]
