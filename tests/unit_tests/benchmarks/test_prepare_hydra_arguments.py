# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every audio benchmark ``prepare()`` survives the argument types the Gym CLI really passes.

``gym eval prepare --benchmark X +prepare_script_args.k=v`` parses ``v`` with the Hydra override grammar and hands
``prepare()`` its OmegaConf value: ``ListConfig`` for ``[a,b]``, ``int`` for ``2``, ``str`` for ``card``. The offline
tests of each benchmark call ``prepare()`` with plain Python values, which is how a ``ListConfig`` that ``json`` cannot
encode went unnoticed until a full run. This module closes the gap: every offline ``prepare()`` test of every
benchmark (``test_<name>_benchmark.py``, discovered, not listed) is re-run with its list arguments delivered as
``ListConfig`` (``hydra_prepare_plugin``), asserting the run ends in rows plus a stamp that parses as JSON.
"""

import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from hydra.core.override_parser.overrides_parser import OverridesParser
from omegaconf import DictConfig, ListConfig

from tests.unit_tests.benchmarks import hydra_prepare_plugin as plugin


BENCHMARK_TESTS = Path(__file__).parent
REPOSITORY = BENCHMARK_TESTS.parents[2]


def _parsed(value: str):
    """The value Hydra's override grammar gives ``+prepare_script_args.k=<value>``."""
    override = OverridesParser.create().parse_override(f"+prepare_script_args.k={value}")
    assert not override.is_sweep_override(), f"{value!r} is a Hydra sweep, not a value"
    return override.value()


def _without_core_collection_options(addopts: str) -> str:
    """Remove outer core collection requirements from a nested, explicitly scoped pytest run."""
    outer_options = {"--core-shard-index", "--core-num-shards", "--core-required-test-file"}
    tokens = iter(shlex.split(addopts))
    retained = []
    for token in tokens:
        if token in outer_options:
            next(tokens, None)
        elif token.split("=", 1)[0] not in outer_options:
            retained.append(token)
    return shlex.join(retained)


@pytest.mark.parametrize("separator", ["=", " "])
def test_the_inner_run_drops_only_the_core_collection_requirements_of_the_outer_run(separator: str) -> None:
    execution = '-m "not sandbox" -n 4 --dist=loadfile --color=yes --cov-fail-under=0 --junitxml="core report.xml"'
    collection = " ".join(
        f"{option}{separator}{value}"
        for option, value in (
            ("--core-shard-index", "3"),
            ("--core-num-shards", "4"),
            ("--core-required-test-file", "cookbook/gepa/test_recipe.py"),
            ("--core-required-test-file", "benchmarks/house_style_dates/tests/test_prepare.py"),
        )
    )
    assert shlex.split(_without_core_collection_options(f"{execution} {collection}")) == shlex.split(execution)
    assert _without_core_collection_options("") == ""


def test_a_bracketed_override_is_a_list_that_arrives_as_a_listconfig() -> None:
    assert _parsed("[a,b]") == ["a", "b"]
    assert isinstance(plugin.hydra_typed(_parsed("[a,b]")), ListConfig)
    assert isinstance(plugin.hydra_typed({"a": 1}), DictConfig)
    assert plugin.hydra_typed("card") == "card" and plugin.hydra_typed(2) == 2


def test_a_bare_comma_separated_override_is_a_hydra_sweep_so_lists_need_brackets() -> None:
    # `+prepare_script_args.subsets=a,b` aborts `gym eval prepare` with "Ambiguous value": pass `[a,b]`.
    override = OverridesParser.create().parse_override("+prepare_script_args.subsets=a,b")
    assert override.is_sweep_override()
    assert _parsed("[a,b]") == ["a", "b"]


def test_the_plugin_fails_a_run_that_wrapped_prepare_but_never_called_a_wrapper(monkeypatch) -> None:
    """A test that imported ``prepare`` by name holds the unwrapped function and would bypass the re-run unnoticed."""
    monkeypatch.setattr(plugin, "WRAPPED_MODULES", ["benchmarks.x.prepare"])
    monkeypatch.setattr(plugin, "CALLS", [])
    session = SimpleNamespace(testscollected=3, exitstatus=0)
    plugin.pytest_sessionfinish(session, 0)
    assert session.exitstatus == pytest.ExitCode.TESTS_FAILED
    # A wrapped call, nothing wrapped, a failed run and an empty run are all left alone.
    for wrapped, calls, collected, status in (
        (["benchmarks.x.prepare"], ["benchmarks.x.prepare"], 3, 0),
        ([], [], 3, 0),
        (["benchmarks.x.prepare"], [], 3, 1),
        (["benchmarks.x.prepare"], [], 0, 0),
    ):
        monkeypatch.setattr(plugin, "WRAPPED_MODULES", wrapped)
        monkeypatch.setattr(plugin, "CALLS", calls)
        session = SimpleNamespace(testscollected=collected, exitstatus=status)
        plugin.pytest_sessionfinish(session, status)
        assert session.exitstatus == status


def test_every_offline_prepare_test_passes_with_hydra_typed_arguments() -> None:
    """Re-run all ``test_<name>_benchmark.py`` offline ``prepare()`` tests with list arguments as ``ListConfig``."""
    tests = sorted(BENCHMARK_TESTS.glob("test_*_benchmark.py"))
    if not tests:
        pytest.skip("no benchmark has a prepare() test yet")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPOSITORY), os.environ.get("PYTHONPATH", "")])}
    # The inner run selects benchmark tests only. Outer shard selection can deselect them all, and the outer
    # required-file guard would reject this scope for not collecting recipe tests. Keep execution/reporting options.
    env["PYTEST_ADDOPTS"] = _without_core_collection_options(env.get("PYTEST_ADDOPTS", ""))
    command = [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-o", "addopts="]
    if env.get("PYTEST_DISABLE_PLUGIN_AUTOLOAD"):
        command += ["-p", "pytest_asyncio.plugin", "-p", "anyio"]
    command += ["-p", "tests.unit_tests.benchmarks.hydra_prepare_plugin", *map(str, tests)]
    result = subprocess.run(command, cwd=REPOSITORY, env=env, capture_output=True, text=True, timeout=1800)
    assert result.returncode == 0, result.stdout[-6000:] + result.stderr[-2000:]
