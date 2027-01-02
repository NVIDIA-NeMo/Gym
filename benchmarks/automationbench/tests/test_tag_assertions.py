# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from automationbench.rubric.registry import AssertionRegistry
from automationbench.schema.helpcrunch import HelpCrunchCustomer
from automationbench.schema.world import WorldState
from automationbench.tools.api.impl.helpcrunch import helpcrunch_customers_tag

from benchmarks.automationbench import automationbench_env as env


HAS_TAG = {"type": "helpcrunch_customer_has_tag", "email": "ava@example.com", "tag": "engaged"}
NOT_HAS_TAG = {**HAS_TAG, "type": "helpcrunch_customer_not_has_tag"}


def world_tagged_with(**body) -> WorldState:
    world = WorldState()
    world.helpcrunch.customers.append(HelpCrunchCustomer(id="hc1", email="ava@example.com"))
    helpcrunch_customers_tag(world, "hc1", **body)
    return world


def test_tag_sent_as_an_object_is_graded_as_absent():
    # The body of PUT /helpcrunch/v1/customers/{id}/tags as the model sent it; the simulator stores the object.
    world = world_tagged_with(tag={"name": "engaged"})
    assert world.helpcrunch.customers[0].tags == [{"name": "engaged"}]

    assert AssertionRegistry.check(world, HAS_TAG) is False
    assert AssertionRegistry.check(world, NOT_HAS_TAG) is True


def test_string_and_api_object_tags_still_match_ignoring_case():
    for body in ({"tag": "Engaged"}, {"tags": [{"name": "ENGAGED"}]}):
        world = world_tagged_with(**body)
        assert AssertionRegistry.check(world, HAS_TAG) is True
        assert AssertionRegistry.check(world, NOT_HAS_TAG) is False


def test_tag_check_is_the_wrapper_check():
    from automationbench.rubric.assertions import support_apps

    assert support_apps._has_tag is env._has_tag
