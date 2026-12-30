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
"""The model servers a `service:` reference can fill whole.

`SERVER_TYPE_FIELDS` names the URL, model and key fields of each server type, and `URL_FIELD_TAKES_LIST` says
whether its URL field takes a list. Submit does not read the model servers' configs, so these tests are what keep
both tables, and the fields they name, true to the servers.
"""

import ast
from pathlib import Path

import pytest

from nemo_gym.orchestration.service_refs import SERVER_TYPE_FIELDS, URL_FIELD_TAKES_LIST


ROOT = Path(__file__).resolve().parents[3]
CONFIG_CLASS = {"vllm_model": "VLLMModelConfig", "openai_model": "SimpleModelServerConfig"}


def _config_fields(server_type: str) -> dict[str, str]:
    """The annotated fields of a model server's config class, by name, with the annotation's source text. The
    server is parsed, not imported: its dependencies are not the core suite's."""
    tree = ast.parse((ROOT / "responses_api_models" / server_type / "app.py").read_text())
    config = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == CONFIG_CLASS[server_type]
    )
    return {
        node.target.id: ast.unparse(node.annotation)
        for node in config.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }


def test_the_two_tables_describe_the_same_url_fields():
    assert {(server_type, fields[0]) for server_type, fields in SERVER_TYPE_FIELDS.items()} == set(
        URL_FIELD_TAKES_LIST
    )


def test_every_supported_server_type_has_a_config_to_check_against():
    assert set(SERVER_TYPE_FIELDS) == set(CONFIG_CLASS)


@pytest.mark.parametrize("server_type", sorted(SERVER_TYPE_FIELDS))
def test_the_fields_a_reference_fills_exist_on_the_server_config(server_type):
    missing = [field for field in SERVER_TYPE_FIELDS[server_type] if field not in _config_fields(server_type)]
    assert not missing, f"{server_type}'s config has no field {missing}: update SERVER_TYPE_FIELDS"


@pytest.mark.parametrize("server_type", sorted(SERVER_TYPE_FIELDS))
def test_the_url_field_takes_a_list_exactly_when_the_table_says_so(server_type):
    url_field = SERVER_TYPE_FIELDS[server_type][0]
    annotation = _config_fields(server_type)[url_field]
    assert URL_FIELD_TAKES_LIST[(server_type, url_field)] == ("List[" in annotation or "list[" in annotation), (
        f"{server_type}.{url_field} is annotated {annotation}: update URL_FIELD_TAKES_LIST"
    )
