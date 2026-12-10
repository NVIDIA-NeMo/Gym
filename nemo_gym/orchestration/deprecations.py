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
"""Config fields `gym eval submit` still accepts but has replaced.

Each deprecation is a plain function on the raw config dict, run before the strict schema validates it, so the old
keys are gone by the time `extra="forbid"` looks. `SubmitConfig` calls `translate_deprecated` once. At the end of a
window an entry keeps its `applies` and its `rewrite` raises with the replacement; the entry is deleted later.
"""

from dataclasses import dataclass
from typing import Any, Callable


REMOVE_IN = "0.11.0"
MIGRATION_PAGE = "orchestration/migration"

_MODEL_SERVICE_TYPES = ("vllm", "vllm_pd")
_OLD_POLICY_FIELDS = ("policy_model", "policy_host", "policy_model_type")
_OLD_DEFAULT_POLICY_TYPE = "openai_model"


@dataclass(frozen=True)
class Deprecation:
    name: str
    remove_in: str
    applies: Callable[[dict[str, Any]], bool]
    # The new raw dict, and the message that shows the user the new form with their own values. The flag says the
    # dict is a saved config read back.
    rewrite: Callable[[dict[str, Any], bool], tuple[dict[str, Any], str]]


def _policy_fields_apply(raw: dict[str, Any]) -> bool:
    driver = raw.get("driver")
    return isinstance(driver, dict) and any(field in driver for field in _OLD_POLICY_FIELDS)


def _rewrite_policy_fields(raw: dict[str, Any], saved_config: bool) -> tuple[dict[str, Any], str]:
    driver = dict(raw["driver"])
    name = driver.pop("policy_model", None)
    host = driver.pop("policy_host", None)
    given_type = driver.pop("policy_model_type", None)
    model_type = _OLD_DEFAULT_POLICY_TYPE if given_type is None else given_type
    raw = {**raw, "driver": driver}
    benchmarks = driver.get("benchmarks")
    if not isinstance(benchmarks, dict):
        return raw, ""

    services = raw.get("services") if isinstance(raw.get("services"), dict) else {}
    model_services = [
        service_name
        for service_name, service in services.items()
        if isinstance(service, dict) and service.get("type") in _MODEL_SERVICE_TYPES
    ]
    benchmarks = {key: dict(bench) if isinstance(bench, dict) else bench for key, bench in benchmarks.items()}
    driver["benchmarks"] = benchmarks
    translated = False
    for bench_name, bench in benchmarks.items():
        if not isinstance(bench, dict):
            continue
        run = dict(bench.get("run") or {})
        if model_type == "":
            if bench.get("command") is None and "policy_model" not in run:
                run["policy_model"] = {}
                translated = True
        elif name is not None:
            if bench.get("command") is not None:
                if saved_config:
                    # The saved run already holds the policy keys the old config wrote for the command to read.
                    bench["policy_service"], bench["policy_model_type"] = name, model_type
                elif len(model_services) > 1:
                    raise ValueError(
                        f"Benchmark '{bench_name}' runs a `command` and services has several model services "
                        f"({', '.join(model_services)}); `driver.policy_model: {name}` used to choose its policy, "
                        "and a `command` benchmark has no `run` to hold a reference. Keep one model service in "
                        "`services`, or run the benchmark through `gym eval run`."
                    )
                continue
            if "policy_model" in run:
                raise ValueError(
                    f"Benchmark '{bench_name}' run config sets `policy_model` but `driver.policy_model` is also set "
                    f"('{name}'). Remove `driver.policy_model`, `policy_host` and `policy_model_type`."
                )
            run["policy_model"] = {"responses_api_models": {model_type: f"service:{name}"}}
            translated = True
        if run or "run" in bench:
            bench["run"] = run

    lines = [
        f"`driver.policy_model`, `policy_host` and `policy_model_type` are deprecated and will be removed in "
        f"{REMOVE_IN} (migration: {MIGRATION_PAGE})."
    ]
    if translated and name is not None and model_type != "":
        lines.append(
            "Write this in each benchmark's `run` instead:\n"
            f"  policy_model:\n    responses_api_models:\n      {model_type}: service:{name}"
        )
    elif translated:
        lines.append('`policy_model_type: ""` became `run.policy_model: {}` in each benchmark.')
    if host not in (None, "localhost"):
        lines.append(
            f"`policy_host: {host}` is ignored: the policy is addressed by its `service:` reference. For an address "
            "callers outside the job can route to, set the policy server's URL field in `run.policy_model` yourself."
        )
    return raw, "\n".join(lines)


POLICY_FIELDS = Deprecation(
    name="policy_fields",
    remove_in=REMOVE_IN,
    applies=_policy_fields_apply,
    rewrite=_rewrite_policy_fields,
)

DEPRECATIONS = [POLICY_FIELDS]


def translate_deprecated(raw: dict[str, Any], *, saved_config: bool = False) -> tuple[dict[str, Any], list[str]]:
    """`raw` with every deprecated field rewritten, and one notice per deprecation that applied.

    `raw` is not modified. `saved_config` says the dict is a saved config read back: a rewrite that would reject a
    config the user can fix keeps what the saved run already holds instead, and the caller reports at info level.
    """
    notices: list[str] = []
    for deprecation in DEPRECATIONS:
        if deprecation.applies(raw):
            raw, notice = deprecation.rewrite(raw, saved_config)
            notices.append(notice)
    return raw, notices
