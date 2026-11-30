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
"""What every `gym eval submit` config model shares: the strict base class, and how `env` values (`lit:`, `host:`
and `runtime:`) are resolved and written back."""

import os
import re
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    PrivateAttr,
    SerializationInfo,
    field_serializer,
    model_validator,
)


# Reject unknown fields on all config models so typos in YAML surface immediately.
class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


ENV_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


# Canonical marker left on a resolved `env` value for `runtime:VAR` entries. Executors
# (e.g. slurm_script.py) detect this prefix and emit an unquoted shell reference instead
# of a literal, so the value is picked up from the job's actual environment at run time.
RUNTIME_ENV_PREFIX = "runtime:"


# `model_dump` context flag: write each `host:` env value as its `host:VAR` reference, so a
# record meant for other readers never holds the submitter's resolved secrets.
HOST_ENV_REFS = "host_env_refs"


# `model_validate` context flag for reading a config that `persist()` saved. Records written before
# `lit:` was kept on the dump hold literals without a prefix; this reads such a value as `lit:`.
SAVED_CONFIG = "saved_config"


class HostEnvRefs(BaseModel):
    """Remembers which `env` values came from `host:` so a dump can write the reference back."""

    _host_env_refs: dict[str, str] = PrivateAttr(default_factory=dict)

    @model_validator(mode="wrap")
    @classmethod
    def _keep_host_env_refs(cls, data: Any, handler: Any) -> Any:
        model = handler(data)
        raw = data.get("env") if isinstance(data, dict) else None
        if isinstance(raw, dict):
            model._host_env_refs = {k: v for k, v in raw.items() if isinstance(v, str) and v.startswith("host:")}
        return model

    @field_serializer("env", check_fields=False)
    def _serialize_env(self, env: dict[str, str], info: SerializationInfo) -> dict[str, str]:
        if info.context and info.context.get(HOST_ENV_REFS):
            # Every value keeps a prefix so the record validates again. A resolved `runtime:` value already
            # carries its own; anything else that did not come from `host:` is a literal.
            return {
                k: self._host_env_refs.get(k) or (v if v.startswith(RUNTIME_ENV_PREFIX) else f"lit:{v}")
                for k, v in env.items()
            }
        return env


def resolve_env_dict(env: dict[str, str], *, saved_config: bool = False) -> dict[str, str]:
    """Resolve `lit:`/`host:`/`runtime:` prefixes on `env` values. Every value must use one
    of these prefixes; a missing or misspelled prefix raises rather than being guessed at.
    `saved_config` reads a value without a prefix as `lit:` (see SAVED_CONFIG).

    - `lit:VALUE` -> literal VALUE.
    - `host:VAR` -> read from os.environ[VAR] on the machine running `gym eval submit`;
      raises if VAR isn't set there.
    - `runtime:VAR` -> left unresolved; canonicalized to `runtime:VAR` for executors to
      pick up and reference from the job's own environment at run time.
    """
    resolved = {}
    for key, raw in env.items():
        if raw.startswith("lit:"):
            resolved[key] = raw[len("lit:") :]
        elif raw.startswith("host:"):
            var = raw[len("host:") :]
            if not ENV_VAR_NAME_RE.match(var):
                raise ValueError(f"env[{key!r}]: {var!r} is not a valid environment variable name for host:{var}")
            value = os.environ.get(var)
            if value is None:
                raise ValueError(
                    f"env[{key!r}] references host:{var}, but {var!r} is not set in the submitting shell's environment"
                )
            resolved[key] = value
        elif raw.startswith(RUNTIME_ENV_PREFIX):
            var = raw[len(RUNTIME_ENV_PREFIX) :]
            if not ENV_VAR_NAME_RE.match(var):
                raise ValueError(f"env[{key!r}]: {var!r} is not a valid environment variable name for runtime:{var}")
            resolved[key] = f"{RUNTIME_ENV_PREFIX}{var}"
        elif saved_config:
            resolved[key] = raw
        else:
            raise ValueError(
                f"env[{key!r}]: {raw!r} must start with one of the prefixes 'lit:', 'host:', or 'runtime:'"
            )
    return resolved
