# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib

import requests
from pytest import MonkeyPatch, fixture

from resources_servers.newton_bench.setup_newton_bench import ensure_newton_bench


def pytest_configure(config):
    ensure_newton_bench()


@fixture(autouse=True)
def placeholder_judge_key(monkeypatch: MonkeyPatch) -> None:
    """Give NewtonBench's symbolic judge a placeholder key, so setup_webserver starts, and keep it off the network.

    A test that reaches the judge sees each API attempt fail at once, unless it patches ``requests.post`` itself.
    """
    keys = importlib.import_module("utils.call_llm_api").keys
    monkeypatch.setitem(keys, "oa", None)
    monkeypatch.setitem(keys, "or", "placeholder-key")

    def no_network(*args, **kwargs):
        raise requests.ConnectionError("newton_bench tests do not reach the judge API")

    monkeypatch.setattr("requests.post", no_network)
