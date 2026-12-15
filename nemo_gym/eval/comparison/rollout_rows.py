# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read what the records of a run's rollouts file name for each of its aggregate entries, for `gym eval compare`.

The comparison reads its metrics and task digests from the aggregate metrics. Which agent ran a result and which model
server it called as its policy are recorded only on the result's record, so the model check reads the rollouts file,
once per run; a run whose rollouts file is gone is checked without it.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import orjson

from nemo_gym.config.global_config import AGENT_REF_KEY_NAME, ENVIRONMENT_SERVER_STAMP_KEY_NAME
from nemo_gym.eval.comparison.schema import RunFile


# The model server a record's agent called as its policy, as rollout collection records it on every record. Spelled
# out rather than imported, as the run health report does, because importing it loads all of rollout collection.
POLICY_MODEL_SERVER_KEY = "ng_policy_model_server"
_MARKERS = tuple(f'"{key}"'.encode() for key in (AGENT_REF_KEY_NAME, POLICY_MODEL_SERVER_KEY))


@dataclass(frozen=True)
class EntryRecords:
    """What the records of one aggregate entry name: the agents that ran them and their policy model servers."""

    agents: frozenset[str] = frozenset()
    policy_model_servers: frozenset[str] = frozenset()


def _belongs(row: Mapping[str, object], name: str, entry: Mapping[str, object]) -> bool:
    """Whether a record belongs to the aggregate entry ``name``.

    A record belongs to the entry when its Environment Server (`_ng_environment_server`) is the entry's. A record or
    entry without one, from a run collected before rollout collection recorded it, matches by its agent's name, and a
    record without an agent belongs to every entry.
    """
    stamp, server = row.get(ENVIRONMENT_SERVER_STAMP_KEY_NAME), entry.get(ENVIRONMENT_SERVER_STAMP_KEY_NAME)
    if isinstance(stamp, str) and isinstance(server, str):
        return stamp == server
    reference = row.get(AGENT_REF_KEY_NAME)
    return (reference.get("name") if isinstance(reference, Mapping) else None) in (None, name)


def read_entry_records(source: RunFile) -> dict[str, EntryRecords]:
    """For each aggregate entry of the source, the agents and policy model servers its records name.

    Reads the rollouts file once and decodes each record that names either; a line that names neither is skipped
    unparsed, as is one that is not a record. A source without a readable rollouts file names none.
    """
    agents: dict[str, set[str]] = {name: set() for name in source.entries_by_agent}
    servers: dict[str, set[str]] = {name: set() for name in source.entries_by_agent}
    try:
        rollouts = source.rollouts_jsonl_fpath.open("rb")
    except OSError:
        rollouts = None
    if rollouts is not None:
        with rollouts:
            for line in rollouts:
                if not any(marker in line for marker in _MARKERS):
                    continue
                try:
                    row = orjson.loads(line)
                except orjson.JSONDecodeError:
                    continue
                if not isinstance(row, dict):
                    continue
                reference, server = row.get(AGENT_REF_KEY_NAME), row.get(POLICY_MODEL_SERVER_KEY)
                agent = reference.get("name") if isinstance(reference, dict) else None
                for name, entry in source.entries_by_agent.items():
                    if not _belongs(row, name, entry):
                        continue
                    if isinstance(agent, str) and agent:
                        agents[name].add(agent)
                    if isinstance(server, str) and server:
                        servers[name].add(server)
    return {
        name: EntryRecords(agents=frozenset(agents[name]), policy_model_servers=frozenset(servers[name]))
        for name in source.entries_by_agent
    }
