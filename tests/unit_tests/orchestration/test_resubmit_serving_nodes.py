# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`gym eval resubmit --recover --serving-nodes N --serving-reason R`: a journaled move to fewer serving nodes."""

import copy
import json
from pathlib import Path

import pytest
import yaml

from nemo_gym.cli.main import build_parser
from nemo_gym.orchestration.api import HOST_ENV_REFS, SAVED_CONFIG, SubmitConfig
from nemo_gym.orchestration.executors.slurm.chain import (
    REPIN_JOURNAL_NAME,
    SERVING_SIZE_JOURNAL_NAME,
    IncompatibleRerenderError,
    _serving_nodes_config,
)
from nemo_gym.orchestration.executors.slurm.script import build_sbatch_script
from nemo_gym.rollouts.rollout_recovery import _SERVER_RUNTIME_OPTIONS, _is_semantic
from tests.unit_tests.orchestration.test_eval_resubmit import _handle
from tests.unit_tests.orchestration.test_eval_resubmit import _local_index as _local_index
from tests.unit_tests.orchestration.test_eval_resubmit import slurm_bin as slurm_bin
from tests.unit_tests.orchestration.test_resubmit_repin import NEW, OLD, _digests
from tests.unit_tests.orchestration.test_resubmit_repin import launcher_at as launcher_at
from tests.unit_tests.orchestration.test_resubmit_walltime import (
    _launcher_at_the_pinned_revision as _launcher_at_the_pinned_revision,
)
from tests.unit_tests.orchestration.test_resubmit_walltime import _timed_run


def _run_with_a_server_on_each_of_14_nodes(tmp_path: Path) -> Path:
    """``_timed_run`` whose policy model runs one 4-GPU server on each of 14 nodes, with 128 rollouts at once."""
    job_dir = _timed_run(tmp_path)
    saved_path = job_dir.parent / "resolved-config.yaml"
    raw = yaml.safe_load(saved_path.read_text())
    raw["services"] = {
        "policy": {
            "type": "vllm",
            "container": "vllm:latest",
            "model": "org/model",
            "node_pool": "gpu",
            "server_per_node": True,
            "tensor_parallel_size": 4,
            "extra_args": "--max-model-len 262144",
        }
    }
    raw["compute"]["cluster"]["node_pools"] = {"gpu": {"partition": "batch", "nodes": 14, "gpus_per_node": 4}}
    raw["driver"]["policy_model"] = "policy"
    raw["driver"]["benchmarks"]["gsm8k"]["run"] = {"num_samples_in_parallel": 128, "temperature": 0.6}
    config = SubmitConfig.model_validate(raw, context={SAVED_CONFIG: True})
    saved_path.write_text(yaml.safe_dump(config.model_dump(mode="json", context={HOST_ENV_REFS: True})))
    compute = config.compute["cluster"]
    (job_dir / "job.sh").write_text(
        build_sbatch_script(config, "gsm8k", config.driver.benchmarks["gsm8k"], compute, job_dir)
    )
    return job_dir


def test_the_run_continues_on_fewer_nodes_with_every_other_setting_as_saved(tmp_path, slurm_bin) -> None:
    from nemo_gym.orchestration.submit import recover

    job_dir = _run_with_a_server_on_each_of_14_nodes(tmp_path)
    run_dir = job_dir.parent
    before = _digests(job_dir)
    saved = yaml.safe_load((run_dir / "resolved-config.yaml").read_text())
    assert "#SBATCH --nodes=14" in (job_dir / "job.sh").read_text()

    out = recover(*_handle(job_dir), serving_nodes=2, serving_reason="9 rollouts left")

    assert out.dispatched == "resubmit", out.decision.reason
    script = (job_dir / "job.sh").read_text()
    assert "#SBATCH --nodes=2" in script and "#SBATCH --nodes=14" not in script
    assert "+num_samples_in_parallel=18" in script and "+temperature=0.6" in script
    assert "GYM_POOL_GPU_NODE_1}" in script and "GYM_POOL_GPU_NODE_2}" not in script
    rendered = yaml.safe_load((run_dir / "resolved-config.yaml").read_text())
    run = rendered["driver"]["benchmarks"]["gsm8k"]["run"]
    assert rendered["compute"]["cluster"]["node_pools"]["gpu"]["nodes"] == 2
    assert run["num_samples_in_parallel"] == 18 and len(run["policy_base_url"]) == 2
    # Nothing but the node count, the rollout concurrency and the address list moved.
    expected = copy.deepcopy(saved)
    expected["compute"]["cluster"]["node_pools"]["gpu"]["nodes"] = 2
    expected["driver"]["benchmarks"]["gsm8k"]["run"] |= {
        "num_samples_in_parallel": 18,
        "policy_base_url": saved["driver"]["benchmarks"]["gsm8k"]["run"]["policy_base_url"][:2],
    }
    assert rendered == expected
    [entry] = [json.loads(line) for line in (run_dir / SERVING_SIZE_JOURNAL_NAME).read_text().splitlines()]
    assert entry["actor"] and entry["at"]
    assert {k: v for k, v in entry.items() if k not in ("actor", "at")} == {
        "benchmark": "gsm8k",
        "node_pool": "gpu",
        "nodes": {"from": 14, "to": 2},
        "number_of_instances": {"from": 1, "to": 1},
        "num_samples_in_parallel": {"from": 128, "to": 18},
        "reason": "9 rollouts left",
    }
    assert list(job_dir.glob("job.sh.pre-serving-size-*"))
    assert _digests(job_dir) == before  # saved rows and spent budgets are untouched


@pytest.mark.parametrize(
    "nodes,reason,error",
    [
        (14, "same", "not a node count from 1 to 13"),
        (0, "none", "not a node count from 1 to 13"),
        (2, "  ", "nonempty --serving-reason"),
    ],
)
def test_a_size_that_is_not_smaller_or_a_blank_reason_is_refused_before_anything_changes(
    tmp_path, slurm_bin, nodes, reason, error
) -> None:
    from nemo_gym.orchestration.submit import recover

    job_dir = _run_with_a_server_on_each_of_14_nodes(tmp_path)
    old_script = (job_dir / "job.sh").read_text()
    with pytest.raises(ValueError, match=error):
        recover(*_handle(job_dir), serving_nodes=nodes, serving_reason=reason)
    assert (job_dir / "job.sh").read_text() == old_script
    assert not (job_dir.parent / SERVING_SIZE_JOURNAL_NAME).exists()


def test_a_launcher_at_another_commit_than_the_run_needs_a_repin_in_the_same_call(
    tmp_path, slurm_bin, launcher_at
) -> None:
    from nemo_gym.orchestration.submit import recover

    job_dir = _run_with_a_server_on_each_of_14_nodes(tmp_path)
    run_dir = job_dir.parent
    old_script = (job_dir / "job.sh").read_text()
    launcher_at(NEW)  # The run is pinned to Gym OLD, which may not have the option.
    with pytest.raises(IncompatibleRerenderError, match=f"pinned to Gym {OLD}.*this launcher is Gym {NEW}"):
        recover(*_handle(job_dir), auto_repin=False, serving_nodes=4, serving_reason="tail")
    assert (job_dir / "job.sh").read_text() == old_script
    assert not (run_dir / SERVING_SIZE_JOURNAL_NAME).exists()

    out = recover(*_handle(job_dir), repin=NEW, repin_reason="has the option", serving_nodes=4, serving_reason="tail")

    assert out.dispatched == "resubmit", out.decision.reason
    script = (job_dir / "job.sh").read_text()
    assert NEW in script and OLD not in script
    assert "#SBATCH --nodes=4" in script and "+num_samples_in_parallel=36" in script
    assert json.loads((run_dir / REPIN_JOURNAL_NAME).read_text())["to"] == NEW
    assert json.loads((run_dir / SERVING_SIZE_JOURNAL_NAME).read_text())["nodes"] == {"from": 14, "to": 4}


def _seven_engines_of_two_nodes(tmp_path) -> SubmitConfig:
    """Seven instances that each span two 4-GPU nodes, behind the gateway that routes between instances."""
    return SubmitConfig.model_validate(
        {
            "services": {
                "policy": {
                    "type": "vllm",
                    "container": "vllm:latest",
                    "model": "org/model",
                    "tensor_parallel_size": 8,
                    "number_of_instances": 7,
                }
            },
            "compute": {
                "cluster": {
                    "type": "slurm",
                    "account": "a",
                    "node_pools": {"gpu": {"partition": "batch", "nodes": 14, "gpus_per_node": 4}},
                }
            },
            "driver": {
                "policy_model": "policy",
                "benchmarks": {"gsm8k": {"run": {"max_resident_rollout_tasks": 70, "num_samples_in_parallel": "64"}}},
            },
            "job": {"output_path": str(tmp_path)},
        }
    )


def test_instances_shrink_with_the_nodes_and_only_to_a_whole_number_started_the_same_way(tmp_path) -> None:
    config = _seven_engines_of_two_nodes(tmp_path)

    target, change = _serving_nodes_config(config, "cluster", "gsm8k", 4)

    assert target.services["policy"].number_of_instances == 2
    assert target.compute["cluster"].node_pools["gpu"].nodes == 4
    run = target.driver.benchmarks["gsm8k"].run
    # A concurrency that is not a plain number (here a string) is left as saved, and not journaled.
    assert run["max_resident_rollout_tasks"] == 20 and run["num_samples_in_parallel"] == "64"
    assert change == {
        "node_pool": "gpu",
        "nodes": {"from": 14, "to": 4},
        "number_of_instances": {"from": 7, "to": 2},
        "max_resident_rollout_tasks": {"from": 70, "to": 20},
    }
    assert config.compute["cluster"].node_pools["gpu"].nodes == 14  # the saved config is not edited in place
    with pytest.raises(ValueError, match="no whole number of the 7 instances"):
        _serving_nodes_config(config, "cluster", "gsm8k", 3)
    # One instance needs no gateway, so two nodes would start the model server another way.
    with pytest.raises(ValueError, match="another way than the saved 14"):
        _serving_nodes_config(config, "cluster", "gsm8k", 2)


def test_a_run_without_a_model_service_of_its_own_is_refused(tmp_path) -> None:
    config = _seven_engines_of_two_nodes(tmp_path)
    hosted = config.model_copy(update={"driver": config.driver.model_copy(update={"policy_model": None})})
    with pytest.raises(ValueError, match="vllm service of its own job"):
        _serving_nodes_config(hosted, "cluster", "gsm8k", 4)


def test_the_settings_that_move_are_not_part_of_what_a_resume_compares() -> None:
    assert not _is_semantic("collection.num_samples_in_parallel")
    assert not _is_semantic("collection.max_resident_rollout_tasks")
    assert "policy_base_url" in _SERVER_RUNTIME_OPTIONS  # addresses are resolved anew by every job


@pytest.mark.parametrize(
    "argv,error",
    [
        (["--recover", "--serving-nodes", "2"], "go together"),
        (["--recover", "--serving-nodes", "2", "--serving-reason", " "], "nonempty"),
        (["--recover", "--serving-reason", "x"], "go together"),
        (["--serving-nodes", "2", "--serving-reason", "x"], "need --recover"),
        (["--recover", "--inspect", "--serving-nodes", "2", "--serving-reason", "x"], "--inspect"),
    ],
)
def test_the_flag_without_a_reason_or_out_of_place_is_a_usage_error(capsys, argv, error) -> None:
    from nemo_gym.cli.main import _eval_resubmit

    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["eval", "resubmit", "--help"])
    assert "--serving-nodes" in capsys.readouterr().out
    args = parser.parse_args(["eval", "resubmit", "job", "bench", *argv])
    with pytest.raises(SystemExit):
        _eval_resubmit(args, [])
    assert error in capsys.readouterr().err
