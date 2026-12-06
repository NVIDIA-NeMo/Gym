# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run one conformance scenario of the thin NOOA agent with training-token capture on.

Usage, from the repository root with the thin agent's Python:
    python -m responses_api_agents.nooa_thin_agent.tests.capture_proof <scenario> <new output dir> [atom|shell]

Prints one JSON object per rollout: ``mask_sample``, Gym's ``_ng_token_capture`` metrics, and how many
output items carry generated token ids after Gym rebuilt the response.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from scripts.harness_conformance import episode


_PROBES = "responses_api_agents.nooa_thin_agent.tests.capture_probe"


def main() -> None:
    scenario, out, agent = sys.argv[1], Path(sys.argv[2]).resolve(), (sys.argv[3:] or ["atom"])[0]
    out.mkdir(parents=True)
    if agent == "atom":
        os.environ["NOOA_THIN_CONFORMANCE_AGENT"] = "atom"
    probe = f"{_PROBES}:TokenAtomProbe" if agent == "atom" else f"{_PROBES}:TokenShellProbe"
    base_settings, base_config = episode._settings, episode._config

    def settings(*args, **kwargs):
        value = base_settings(*args, **kwargs)
        value["probe"] = probe
        return value

    def config(harness, directory, ports, timeout, **kwargs):
        value = base_config(harness, directory, ports, timeout, **kwargs)
        value["token_id_capture"] = {"enabled": True, "dir": str(directory / "token-capture"), "delta_records": True}
        value["probe_agent"]["responses_api_agents"][f"{harness}_agent"]["token_id_capture"] = True
        return value

    episode._settings, episode._config = settings, config
    asyncio.run(episode.run_episode(harness="nooa_thin", scenario_name=scenario, directory=out, timeout=120.0))
    rows = [json.loads(line) for line in (out / "rollouts.jsonl").read_text().splitlines() if line.strip()]
    for row in rows:
        capture = row.get("_ng_token_capture")
        output = (row.get("response") or {}).get("output") or []
        with_tokens = sum(1 for item in output if isinstance(item, dict) and item.get("generation_token_ids"))
        print(
            json.dumps(
                {
                    "mask_sample": row.get("mask_sample"),
                    "_ng_token_capture": capture,
                    "output_items": len(output),
                    "output_items_with_generation_token_ids": with_tokens,
                    "reward": row.get("reward"),
                },
                indent=1,
            )
        )


if __name__ == "__main__":
    main()
