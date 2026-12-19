# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Auto Ontology agent reads BIRD-Interact's c-Interact texts, which the Environment Server writes."""


def test_the_agent_reads_the_servers_c_interact_texts():
    """The agent's tests read copies of the ADK's texts (tests/test_c_interact.py); the copies must be the server's own.

    The agent's modules are not imported here: the core suite would then count the server, which its own tests cover.
    """
    from environment_servers.bird_interact import adk_prompts
    from responses_api_agents.auto_ontology_agent.tests import adk_texts

    copies = [name for name in dir(adk_texts) if name.isupper()]
    assert copies
    for name in copies:
        assert getattr(adk_texts, name) == getattr(adk_prompts, name), name
