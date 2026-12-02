# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Auto Ontology agent reads BIRD-Interact's c-Interact texts, which the Environment Server writes."""


def test_the_agent_reads_the_servers_c_interact_texts():
    """The agent's tests run on copies of the ADK's texts; the copies must be the server's own."""
    from environment_servers.bird_interact import adk_prompts
    from responses_api_agents.auto_ontology_agent import c_interact
    from responses_api_agents.auto_ontology_agent.tests import adk_texts

    copies = [name for name in dir(adk_texts) if name.isupper()]
    assert copies
    for name in copies:
        assert getattr(adk_texts, name) == getattr(adk_prompts, name), name
    instruction = adk_prompts.C_INTERACT_INSTRUCTION.format(
        db_name="alien", db_schema="CREATE TABLE t (a int);", external_kg="[]", max_turn=4
    )
    assert c_interact.read_task(instruction).database == "alien"
    phase_1 = adk_prompts.PHASE_1_MESSAGE.format(amb_user_query="Show the stations.", max_turn=4)
    assert c_interact.read_turn(phase_1).text == "Show the stations."
    follow_up = adk_prompts.FOLLOW_UP_MESSAGE.format(follow_up_query="Now by year.")
    assert c_interact.read_turn(follow_up).kind == "follow_up"
