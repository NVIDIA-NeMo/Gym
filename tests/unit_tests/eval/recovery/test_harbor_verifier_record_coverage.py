# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Harbor environment server runs the task's own verifier, so it owns the verification of its rows.

It binds no resources server, and its rows are observed through the grading record it saves with a graded episode,
which names the environment server. A record naming anyone else leaves the trial unobserved, as before.
"""

import pytest

from nemo_gym.eval.recovery.trials import _verification_owner
from tests.helpers.recovery_health import fixture
from tests.unit_tests.eval.recovery.test_verifier_recorded_trial_coverage import _gate


HARBOR = "harbor_terminal_bench_environment"


def _harbor_run(case="repeats", *, verifier=HARBOR, agent_ref=False):
    """The fixture as a Harbor run saves it: the environment server binds the agent and no resources server, and
    each row carries the grading record the environment server saved (``verifier`` names its owner)."""
    collected = fixture(case)
    servers = collected.quality["provenance"]["servers"]
    del servers["simple_env"], servers["mcqa"]
    servers["simple"]["resources_server"] = None
    servers[HARBOR] = {"kind": "environment_servers", "implementation": "harbor", "agent_server": "simple"}
    for row in collected.results:
        row.update(_ng_environment_server=HARBOR, _ng_result_type="harbor")
        if not agent_ref:
            row.pop("agent_ref", None)
        [invocation] = row["ng_trial_observations"]["verifier_invocations"]
        invocation["grading_operations"] = None
        invocation["grading_record"] = {
            "verifier": verifier,
            "score": row["reward"],
            "verdict": "scored",
            "result_binding_sha256": row["_ng_collected_grading_binding"],
        }
    return collected


@pytest.mark.parametrize("agent_ref", [False, True])
@pytest.mark.parametrize("case", ["repeats", "wrong"])
def test_the_harbor_environments_own_record_observes_its_trials(case, agent_ref):
    collected = _harbor_run(case, agent_ref=agent_ref)
    passed, reason, counts, covered = _gate(collected)
    assert covered is True and passed is True, reason
    assert counts["unobserved"] == 0 and counts["verifier_recorded"] == len(collected.results)


@pytest.mark.parametrize("verifier", ["simple", "mcqa"])
def test_a_record_that_does_not_name_the_harbor_environment_stays_unobserved(verifier):
    passed, reason, counts, covered = _gate(_harbor_run(verifier=verifier))
    assert covered is False and passed is None, reason
    assert counts["verifier_recorded"] == 0 and counts["unobserved"] == 2


def test_another_environment_that_binds_no_resources_server_stays_unowned():
    collected = _harbor_run()
    servers = collected.quality["provenance"]["servers"]
    servers[HARBOR]["implementation"] = "legacy_agent"
    row = collected.results[0] | {"_ng_result_type": "legacy_agent"}
    assert _verification_owner(row, servers) is None


def test_a_harbor_row_saved_by_another_environment_type_is_unowned():
    collected = _harbor_run()
    row = collected.results[0] | {"_ng_result_type": "single_agent_turn"}
    assert _verification_owner(row, collected.quality["provenance"]["servers"]) is None
