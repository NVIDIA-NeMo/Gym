# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`plan_benchmark` and `serve_benchmark` for a benchmark whose config sets `harbor_target`."""

import json
from pathlib import Path

import pytest
import yaml
from omegaconf import OmegaConf

from nemo_gym import NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME
from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.config_types import BaseServerConfig, ConfigError
from nemo_gym.data.tasks.harbor import build_options
from nemo_gym.data.tasks.harbor.hub import DATASETS_DIR_ENV
from nemo_gym.environment.in_process import PlannedBenchmark, TaskRunner, plan_benchmark, serve_benchmark
from nemo_gym.environment.in_process import harbor as harbor_module
from tests.unit_tests.data.tasks.harbor.harbor_build_helpers import PULL_DOCKERFILE, write_base_record, write_task


AGENT_CONFIG = "responses_api_agents/harbor_oracle_agent/configs/harbor_oracle_agent.yaml"
TERMINUS_CONFIG = "responses_api_agents/terminus_2_agent/configs/terminus_2_agent.yaml"
PINNED = "ubuntu@sha256:" + "a" * 64
REPINNED = "ubuntu@sha256:" + "b" * 64
HEAD = BaseServerConfig(host="127.0.0.1", port=4242)


@pytest.fixture
def harbor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A two-task Harbor dataset and a benchmark `fixture_harbor` that runs it with eight repeats, plus two other
    benchmarks with the same target: another harness (`fixture_harbor_terminus`) and the same harness with other
    settings (`fixture_harbor_slow`)."""
    dataset = tmp_path / "datasets" / "fixture_ds"
    for name in ("alpha", "beta"):
        write_task(dataset / name, dockerfile=PULL_DOCKERFILE, extra={})
    write_base_record(dataset)
    presets = {
        "fixture_harbor": {"config_paths": [AGENT_CONFIG], "num_repeats": 8},
        "fixture_harbor_terminus": {"config_paths": [TERMINUS_CONFIG], "num_repeats": 8},
        "fixture_harbor_slow": {"config_paths": [AGENT_CONFIG], "num_repeats": 2},
    }
    for name, settings in presets.items():
        benchmark = tmp_path / "extra" / "benchmarks" / name / "config.yaml"
        benchmark.parent.mkdir(parents=True)
        benchmark.write_text(yaml.safe_dump({"harbor_target": str(dataset), "builds": {"enabled": False}, **settings}))
    monkeypatch.setenv(NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME, str(tmp_path / "extra"))
    monkeypatch.setenv(DATASETS_DIR_ENV, str(tmp_path / "datasets"))
    monkeypatch.setattr(build_options, "_resolve_under_cwd_or_install", lambda relative: tmp_path / relative)
    return dataset


def _plan(work_dir: Path, task_ids: list[str] | None = None, *, sandbox: str | None = "docker") -> PlannedBenchmark:
    return plan_benchmark("fixture_harbor", task_ids=task_ids, work_dir=work_dir, sandbox=sandbox)


class TestPlanHarborBenchmark:
    def test_plans_the_selected_task_as_a_materialized_row(self, harbor: Path, tmp_path: Path) -> None:
        planned = _plan(tmp_path / "work", ["alpha"])

        assert planned.task_ids() == ["alpha"]
        assert planned.plan.selected_task_ids == ["alpha"]
        assert planned.plan.benchmark.name == "fixture_harbor"
        (row,) = planned.rows
        assert row["task_id"] == {"taskset": "fixture_ds", "task_id": "alpha"}
        assert row["task_input"]["responses_create_params"]["input"][0]["content"] == "Do it.\n"

    def test_plans_every_task_once_whatever_the_benchmarks_repeats(self, harbor: Path, tmp_path: Path) -> None:
        planned = _plan(tmp_path / "work")

        assert planned.task_ids() == ["alpha", "beta"]
        assert len(planned.rows) == 2

    def test_a_task_id_is_matched_exactly_not_as_a_pattern(self, harbor: Path, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="No runnable task left"):
            _plan(tmp_path / "work", ["*"])

    def test_a_task_id_the_target_does_not_have_is_refused(self, harbor: Path, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match=r"no tasks with ids \['gamma'\]"):
            _plan(tmp_path / "work", ["alpha", "gamma"])

    def test_a_task_that_cannot_be_prepared_is_left_out_and_listed(self, harbor: Path, tmp_path: Path) -> None:
        write_task(harbor / "gamma", dockerfile=PULL_DOCKERFILE, toml="not = [valid", extra={})

        planned = _plan(tmp_path / "work")

        assert planned.task_ids() == ["alpha", "beta"]
        assert [row["task_id"]["task_id"] for row in planned.rows] == ["alpha", "beta"]
        assert list(planned.harbor.skipped) == ["gamma"]
        assert PlannedBenchmark.from_json(planned.to_json()).harbor.skipped == planned.harbor.skipped

    def test_a_selected_task_that_cannot_be_prepared_is_refused(self, harbor: Path, tmp_path: Path) -> None:
        write_task(harbor / "gamma", dockerfile=PULL_DOCKERFILE, toml="not = [valid", extra={})

        with pytest.raises(ConfigError, match=r"1 selected task\(s\) could not be prepared:\n  gamma: "):
            _plan(tmp_path / "work", ["alpha", "gamma"])

    @pytest.mark.parametrize("key", ["config_paths", "harbor_target"])
    def test_overrides_cannot_change_what_the_benchmark_is(self, harbor: Path, tmp_path: Path, key: str) -> None:
        with pytest.raises(ConfigError, match=f"sets {key} itself; overrides cannot change it"):
            plan_benchmark("fixture_harbor", work_dir=tmp_path / "work", overrides={key: ["other.yaml"]})

        assert not (tmp_path / "work").exists()

    def test_a_work_dir_is_required_because_the_servers_start_from_it(self, harbor: Path) -> None:
        with pytest.raises(ConfigError, match="pass work_dir"):
            plan_benchmark("fixture_harbor")

    def test_records_the_dataset_the_images_and_the_configuration_files(self, harbor: Path, tmp_path: Path) -> None:
        planned = _plan(tmp_path / "work", ["alpha"])

        run = planned.harbor
        assert run.target == str(harbor)
        assert run.agent == "harbor_oracle_agent"
        assert run.sandbox == "docker"
        assert len(run.dataset_digest) == 64
        assert run.images == ("ubuntu:24.04",)
        names = [Path(path).name for path in run.config_paths]
        assert names[0] == "run_config_harbor_oracle_agent.yaml"
        assert "harbor.yaml" in names
        assert all(Path(path).is_file() for path in run.config_paths)

    def test_the_run_config_serves_only_the_selected_task(self, harbor: Path, tmp_path: Path) -> None:
        planned = _plan(tmp_path / "work", ["alpha"])

        run_config = yaml.safe_load(Path(planned.harbor.config_paths[0]).read_text())
        server = run_config["harbor_fixture_5fds_environment"]["environment_servers"]["harbor"]
        assert list(server["tasksets"]["fixture_ds"]["tasks"]) == ["alpha"]

    @pytest.mark.parametrize(
        ("overrides", "required_images"),
        [
            ({}, ()),
            (
                {"harbor_environment_server": {"environment_servers": {"harbor": {"model_sidecar": "${sidecar}"}}}},
                ("model-sidecar",),
            ),
            (
                {
                    "harbor_oracle_agent": {
                        "responses_api_agents": {"harbor_oracle_agent": {"model_sidecar": "${sidecar}"}}
                    }
                },
                ("model-sidecar",),
            ),
            (
                {"harbor_tool_server": {"resources_servers": {"tools": {"tool_sidecar": "${sidecar}"}}}},
                ("tool-sidecar",),
            ),
        ],
    )
    def test_the_plan_names_the_sidecars_the_served_run_asks_for(
        self, harbor: Path, tmp_path: Path, overrides: dict, required_images: tuple
    ) -> None:
        # The sidecar's image comes from the runtime environment, which planning does not have.
        overrides = {"sidecar": {"image": "${oc.env:UNSET_SIDECAR_IMAGE}"}, **overrides}

        planned = plan_benchmark("fixture_harbor", task_ids=["alpha"], overrides=overrides, work_dir=tmp_path / "work")

        assert planned.required_images == required_images

    def test_the_sandbox_provider_config_joins_the_configuration_files(self, harbor: Path, tmp_path: Path) -> None:
        planned = plan_benchmark("fixture_harbor", work_dir=tmp_path / "work", sandbox="docker")

        assert planned.harbor.sandbox == "docker"
        assert any(path.endswith("providers/docker/configs/docker.yaml") for path in planned.harbor.config_paths)

    @pytest.mark.parametrize(
        ("overrides", "expected"),
        [
            ({}, (True, "podman")),
            ({"builds": {"enabled": False, "tool": "docker"}}, (False, "docker")),
        ],
    )
    def test_overrides_win_over_env_yaml_during_preparation(
        self,
        harbor: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        overrides: dict,
        expected: tuple[bool, str],
    ) -> None:
        """`env.yaml` sits above the benchmark's own config; the caller's overrides sit above `env.yaml`."""
        (tmp_path / "env.yaml").write_text(yaml.safe_dump({"builds": {"enabled": True, "tool": "podman"}}))
        monkeypatch.setattr(build_options, "_resolve_under_cwd_or_install", lambda relative: tmp_path / relative)
        seen = {}

        def capture(target, **kwargs):
            seen.update(kwargs)
            raise _Stop

        monkeypatch.setattr(harbor_module, "prepare_target", capture)

        with pytest.raises(_Stop):
            plan_benchmark("fixture_harbor", work_dir=tmp_path / "work", overrides=overrides, sandbox="docker")

        assert (seen["build"].enabled, seen["build"].tool) == expected

    def test_an_empty_selection_is_refused_before_anything_is_prepared(
        self, harbor: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(harbor_module, "prepare_target", lambda *args, **kwargs: pytest.fail("prepared"))

        with pytest.raises(ConfigError, match="task_ids is empty"):
            _plan(tmp_path / "work", [])

        assert not (tmp_path / "work").exists()

    @pytest.mark.parametrize("task_ids", [None, ["alpha"], ["beta", "alpha"]])
    def test_the_plan_the_rows_the_runner_and_the_served_tasks_agree(
        self, harbor: Path, tmp_path: Path, task_ids: list[str] | None
    ) -> None:
        planned = _plan(tmp_path / "work", task_ids)

        expected = sorted(task_ids or ["alpha", "beta"])
        run_config = yaml.safe_load(Path(planned.harbor.config_paths[0]).read_text())
        served = run_config["harbor_fixture_5fds_environment"]["environment_servers"]["harbor"]["tasksets"]
        assert planned.task_ids() == expected
        assert sorted(row["task_id"]["task_id"] for row in planned.rows) == expected
        assert sorted(TaskRunner(planned.rows, registry_server=HEAD).task_ids()) == expected
        assert sorted(served["fixture_ds"]["tasks"]) == expected

    def test_two_plans_in_one_work_dir_keep_their_own_files(self, harbor: Path, tmp_path: Path) -> None:
        first = _plan(tmp_path / "work", ["alpha"])
        second = _plan(tmp_path / "work", ["beta"])

        assert first.harbor.config_paths[0] != second.harbor.config_paths[0]
        for planned, task in ((first, "alpha"), (second, "beta")):
            restored = PlannedBenchmark.from_json(planned.to_json())
            run_config = yaml.safe_load(Path(restored.harbor.config_paths[0]).read_text())
            server = run_config["harbor_fixture_5fds_environment"]["environment_servers"]["harbor"]
            assert list(server["tasksets"]["fixture_ds"]["tasks"]) == [task]

    def test_a_sandbox_is_refused_for_a_benchmark_that_composes_its_own_servers(self) -> None:
        with pytest.raises(ConfigError, match="not one"):
            plan_benchmark("aime24", sandbox="docker")

    def test_refuses_when_no_sandbox_provider_is_configured(
        self, harbor: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(harbor_module, "prepare_target", lambda *args, **kwargs: pytest.fail("prepared"))

        with pytest.raises(ConfigError, match=r"No sandbox provider configured in `sandbox:`; pass `sandbox`"):
            plan_benchmark("fixture_harbor", work_dir=tmp_path / "work")

        assert not (tmp_path / "work").exists()

    @pytest.mark.parametrize("bad_sandbox", ["", "   ", "no_such_provider", 123, {"docker": {}}])
    def test_refuses_empty_blank_unknown_or_non_string_sandbox_argument(
        self, harbor: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_sandbox: object
    ) -> None:
        # Even when env.yaml defines a sandbox block, an explicit invalid sandbox= argument is refused.
        (tmp_path / "env.yaml").write_text(yaml.safe_dump({"sandbox": {"docker": {}}}))
        monkeypatch.setattr(harbor_module, "prepare_target", lambda *args, **kwargs: pytest.fail("prepared"))

        with pytest.raises(ConfigError, match="sandbox"):
            plan_benchmark("fixture_harbor", work_dir=tmp_path / "work", sandbox=bad_sandbox)  # type: ignore[arg-type]

        assert not (tmp_path / "work").exists()

    def test_accepts_sandbox_block_in_benchmark_config(self, harbor: Path, tmp_path: Path) -> None:
        bench = tmp_path / "extra" / "benchmarks" / "fixture_harbor_inline_sb" / "config.yaml"
        bench.parent.mkdir(parents=True)
        bench.write_text(
            yaml.safe_dump(
                {
                    "harbor_target": str(harbor),
                    "builds": {"enabled": False},
                    "config_paths": [AGENT_CONFIG],
                    "sandbox": {"docker": {"create": {"use_init": True}}},
                }
            )
        )

        planned = plan_benchmark("fixture_harbor_inline_sb", task_ids=["alpha"], work_dir=tmp_path / "work")

        assert planned.harbor.sandbox == "docker"
        assert not any(path.endswith("providers/docker/configs/docker.yaml") for path in planned.harbor.config_paths)

    def test_accepts_sandbox_provider_yaml_in_benchmark_config_paths(self, harbor: Path, tmp_path: Path) -> None:
        bench = tmp_path / "extra" / "benchmarks" / "fixture_harbor_cfg_sb" / "config.yaml"
        bench.parent.mkdir(parents=True)
        bench.write_text(
            yaml.safe_dump(
                {
                    "harbor_target": str(harbor),
                    "builds": {"enabled": False},
                    "config_paths": [AGENT_CONFIG, "nemo_gym/sandbox/providers/docker/configs/docker.yaml"],
                }
            )
        )

        planned = plan_benchmark("fixture_harbor_cfg_sb", task_ids=["alpha"], work_dir=tmp_path / "work")

        assert planned.harbor.sandbox == "docker"

    def test_accepts_sandbox_block_in_env_yaml_without_resolving_credentials(
        self, harbor: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("NEMO_GYM_TEST_UNSET_SANDBOX_KEY", raising=False)
        (tmp_path / "env.yaml").write_text(
            "sandbox:\n"
            "  default_metadata:\n"
            "    team: eval\n"
            "  opensandbox:\n"
            "    connection:\n"
            "      api_key: ${oc.env:NEMO_GYM_TEST_UNSET_SANDBOX_KEY}\n"
        )

        planned = plan_benchmark("fixture_harbor", task_ids=["alpha"], work_dir=tmp_path / "work")

        assert planned.harbor.sandbox == "opensandbox"
        assert not any(
            path.endswith("providers/opensandbox/configs/opensandbox.yaml") for path in planned.harbor.config_paths
        )

    def test_accepts_opensandbox_argument_without_credentials_at_plan_time(
        self, harbor: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENSANDBOX_API_KEY", raising=False)

        planned = plan_benchmark(
            "fixture_harbor", task_ids=["alpha"], work_dir=tmp_path / "work", sandbox="opensandbox"
        )

        assert planned.harbor.sandbox == "opensandbox"
        assert any(
            path.endswith("providers/opensandbox/configs/opensandbox.yaml") for path in planned.harbor.config_paths
        )

    def test_accepts_sandbox_block_in_overrides(self, harbor: Path, tmp_path: Path) -> None:
        planned = plan_benchmark(
            "fixture_harbor", task_ids=["alpha"], work_dir=tmp_path / "work", overrides={"sandbox": {"docker": {}}}
        )

        assert planned.harbor.sandbox == "docker"
        assert not any(path.endswith("providers/docker/configs/docker.yaml") for path in planned.harbor.config_paths)

    def test_accepts_sandbox_block_via_interpolation_or_delete_key(self, harbor: Path, tmp_path: Path) -> None:
        planned_interp = plan_benchmark(
            "fixture_harbor",
            task_ids=["alpha"],
            work_dir=tmp_path / "work_interp",
            overrides={"custom_sb": {"docker": None}, "sandbox": "${custom_sb}"},
        )
        assert planned_interp.harbor.sandbox == "docker"

        (tmp_path / "env.yaml").write_text(yaml.safe_dump({"sandbox": {"opensandbox": {}}}))
        planned_swap = plan_benchmark(
            "fixture_harbor",
            task_ids=["alpha"],
            work_dir=tmp_path / "work_swap",
            overrides={"sandbox": {"_delete_key": "opensandbox", "docker": {}}},
        )
        assert planned_swap.harbor.sandbox == "docker"

    @pytest.mark.parametrize(
        ("env_sandbox", "overrides", "sandbox_arg", "match"),
        [
            ({"docker": {}}, {"sandbox": None}, None, "No sandbox provider configured"),
            (None, {"sandbox": {}}, None, "No sandbox provider configured"),
            (None, {"sandbox": {"default_metadata": {"team": "t"}}}, None, "No sandbox provider configured"),
            (None, {"sandbox": "docker"}, None, "must be a mapping"),
            (None, {"sandbox": ["docker"]}, None, "must be a mapping"),
            (None, {"sandbox": {123: {}}}, None, "sandbox provider string"),
            (None, {"sandbox": {"": {}}}, None, "sandbox provider string"),
            (None, {"sandbox": {"docker": {}, "opensandbox": {}}}, None, "multiple sandbox providers"),
            ({"opensandbox": {}}, {}, "docker", "multiple sandbox providers"),
            (None, {"sandbox": "${missing_sandbox_profile}"}, None, "missing_sandbox_profile"),
        ],
    )
    def test_refuses_malformed_empty_or_conflicting_sandbox_blocks(
        self,
        harbor: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        env_sandbox: dict | None,
        overrides: dict,
        sandbox_arg: str | None,
        match: str,
    ) -> None:
        if env_sandbox is not None:
            (tmp_path / "env.yaml").write_text(yaml.safe_dump({"sandbox": env_sandbox}))
        monkeypatch.setattr(harbor_module, "prepare_target", lambda *args, **kwargs: pytest.fail("prepared"))

        with pytest.raises(ConfigError, match=match):
            plan_benchmark("fixture_harbor", work_dir=tmp_path / "work", overrides=overrides, sandbox=sandbox_arg)

        assert not (tmp_path / "work").exists()

    def test_the_planned_benchmark_survives_json(self, harbor: Path, tmp_path: Path) -> None:
        planned = _plan(tmp_path / "work", ["alpha"])

        restored = PlannedBenchmark.from_json(planned.to_json())

        assert restored.harbor == planned.harbor
        assert restored.plan == planned.plan
        assert restored.rows == planned.rows

    def test_a_plan_saved_without_a_harbor_record_still_loads(self, harbor: Path, tmp_path: Path) -> None:
        saved = json.loads(_plan(tmp_path / "work", ["alpha"]).to_json())
        del saved["harbor"]

        assert PlannedBenchmark.from_json(json.dumps(saved)).harbor is None


class TestChangedInputs:
    def test_the_same_inputs_plan_the_same_digests_in_another_work_dir(self, harbor: Path, tmp_path: Path) -> None:
        first = _plan(tmp_path / "one", ["alpha"])
        second = _plan(tmp_path / "two", ["alpha"])

        assert first.task_digests() == second.task_digests()
        assert first.harbor.dataset_digest == second.harbor.dataset_digest
        assert first.harbor.images == second.harbor.images

    def test_a_changed_verifier_changes_the_task_digest(self, harbor: Path, tmp_path: Path) -> None:
        before = _plan(tmp_path / "one", ["alpha"])
        (harbor / "alpha" / "tests" / "test.sh").write_text("#!/bin/bash\necho 0 > /logs/verifier/reward.txt\n")

        after = _plan(tmp_path / "two", ["alpha"])

        assert after.task_digests()["alpha"] != before.task_digests()["alpha"]

    def test_a_change_to_a_task_that_is_not_selected_still_changes_every_task_digest(
        self, harbor: Path, tmp_path: Path
    ) -> None:
        """Each row carries its dataset's digest, which covers every task folder, selected or not."""
        before = _plan(tmp_path / "one", ["alpha"])
        (harbor / "beta" / "tests" / "test.sh").write_text("#!/bin/bash\necho 0 > /logs/verifier/reward.txt\n")

        after = _plan(tmp_path / "two", ["alpha"])

        assert after.harbor.dataset_digest != before.harbor.dataset_digest
        assert after.task_digests() != before.task_digests()

    def test_a_changed_task_image_changes_the_recorded_images(self, harbor: Path, tmp_path: Path) -> None:
        records = harbor / "compose-images.json"
        record = json.loads(records.read_text())["ubuntu:24.04"]
        records.write_text(json.dumps({"ubuntu:24.04": {**record, "image": PINNED}}))
        before = _plan(tmp_path / "one", ["alpha"])
        records.write_text(json.dumps({"ubuntu:24.04": {**record, "image": REPINNED}}))

        after = _plan(tmp_path / "two", ["alpha"])

        assert before.harbor.images == (PINNED,)
        assert after.harbor.images == (REPINNED,)
        assert after.task_digests() == before.task_digests()


class _Stop(Exception):
    pass


class _FakeServerSupervisor:
    started_with = None

    def start(self, parser_config) -> None:
        type(self).started_with = parser_config

    def shutdown(self) -> None:
        pass


class TestServeHarborBenchmark:
    @pytest.fixture(autouse=True)
    def fakes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _FakeServerSupervisor.started_with = None
        monkeypatch.setattr("nemo_gym.environment.in_process.serving.ServerSupervisor", _FakeServerSupervisor)
        monkeypatch.setattr(ServerClient, "load_head_server_config", classmethod(lambda cls: HEAD))

    def test_starts_the_servers_from_the_planned_configuration(self, harbor: Path, tmp_path: Path) -> None:
        planned = _plan(tmp_path / "work", ["alpha"])

        with serve_benchmark("fixture_harbor", planned=planned, overrides={"policy_base_url": "http://model/v1"}):
            pass

        initial = _FakeServerSupervisor.started_with.initial_global_config_dict
        paths = list(initial["config_paths"])
        assert paths[:-1] == list(planned.harbor.config_paths)
        assert paths[-1].endswith("responses_api_models/openai_model/configs/openai_model.yaml")
        assert OmegaConf.to_container(initial)["policy_base_url"] == "http://model/v1"

    def test_the_planned_benchmark_is_required(self, harbor: Path) -> None:
        with pytest.raises(ConfigError, match="PlannedBenchmark that plan_benchmark returned"):
            with serve_benchmark("fixture_harbor"):
                pass
        assert _FakeServerSupervisor.started_with is None

    def test_a_plan_of_a_benchmark_without_a_harbor_record_is_refused(self, harbor: Path, tmp_path: Path) -> None:
        planned = _plan(tmp_path / "work", ["alpha"])
        plain = PlannedBenchmark(plan=planned.plan, rows=planned.rows)

        with pytest.raises(ConfigError, match="PlannedBenchmark that plan_benchmark returned"):
            with serve_benchmark("fixture_harbor", planned=plain):
                pass

    def test_a_plan_for_another_target_is_refused(self, harbor: Path, tmp_path: Path) -> None:
        planned = _plan(tmp_path / "work", ["alpha"])
        other = PlannedBenchmark(
            plan=planned.plan,
            rows=planned.rows,
            harbor=type(planned.harbor)(**{**vars(planned.harbor), "target": "x"}),
        )

        with pytest.raises(ConfigError, match="plan is for Harbor target 'x'"):
            with serve_benchmark("fixture_harbor", planned=other):
                pass

    @pytest.mark.parametrize("other", ["fixture_harbor_terminus", "fixture_harbor_slow"])
    def test_a_plan_for_another_benchmark_with_the_same_target_is_refused(
        self, harbor: Path, tmp_path: Path, other: str
    ) -> None:
        planned = _plan(tmp_path / "work", ["alpha"])

        with pytest.raises(ConfigError, match="The plan is for benchmark 'fixture_harbor'"):
            with serve_benchmark(other, planned=planned):
                pass
        assert _FakeServerSupervisor.started_with is None

    def test_verifier_logs_go_to_a_folder_of_serving_that_is_removed_when_the_servers_stop(
        self, harbor: Path, tmp_path: Path
    ) -> None:
        planned = _plan(tmp_path / "work", ["alpha"])

        with serve_benchmark("fixture_harbor", planned=planned):
            initial = _FakeServerSupervisor.started_with.initial_global_config_dict
            served = Path(initial["harbor_fixture_5fds_environment"]["environment_servers"]["harbor"]["artifacts_dir"])
            assert served.is_dir()

        plan_folder = Path(planned.harbor.config_paths[0]).parent
        assert not served.is_relative_to(plan_folder.resolve())
        assert not served.exists()

    def test_a_given_artifacts_dir_receives_the_verifier_logs_and_is_kept(self, harbor: Path, tmp_path: Path) -> None:
        planned = _plan(tmp_path / "work", ["alpha"])

        with serve_benchmark("fixture_harbor", planned=planned, artifacts_dir=tmp_path / "kept"):
            pass

        initial = _FakeServerSupervisor.started_with.initial_global_config_dict
        server = initial["harbor_fixture_5fds_environment"]["environment_servers"]["harbor"]
        assert server["artifacts_dir"] == str((tmp_path / "kept").resolve())
        assert (tmp_path / "kept").is_dir()

    @pytest.mark.parametrize("key", ["config_paths", "harbor_target"])
    def test_serving_overrides_cannot_change_what_the_benchmark_is(
        self, harbor: Path, tmp_path: Path, key: str
    ) -> None:
        planned = _plan(tmp_path / "work", ["alpha"])

        with pytest.raises(ConfigError, match=f"sets {key} itself; overrides cannot change it"):
            with serve_benchmark("fixture_harbor", planned=planned, overrides={key: ["other.yaml"]}):
                pass
        assert _FakeServerSupervisor.started_with is None

    def test_a_plan_whose_files_are_on_another_machine_is_refused(self, harbor: Path, tmp_path: Path) -> None:
        planned = _plan(tmp_path / "work", ["alpha"])
        Path(planned.harbor.config_paths[0]).unlink()

        with pytest.raises(ConfigError, match="plan it again here"):
            with serve_benchmark("fixture_harbor", planned=planned):
                pass

    def test_serves_when_sandbox_comes_from_benchmark_config_or_env_yaml(self, harbor: Path, tmp_path: Path) -> None:
        bench = tmp_path / "extra" / "benchmarks" / "fixture_harbor_inline_sb" / "config.yaml"
        bench.parent.mkdir(parents=True)
        bench.write_text(
            yaml.safe_dump(
                {
                    "harbor_target": str(harbor),
                    "builds": {"enabled": False},
                    "config_paths": [AGENT_CONFIG],
                    "sandbox": {"docker": {}},
                }
            )
        )
        planned_cfg = plan_benchmark("fixture_harbor_inline_sb", task_ids=["alpha"], work_dir=tmp_path / "work_cfg")
        with serve_benchmark("fixture_harbor_inline_sb", planned=planned_cfg):
            pass
        assert _FakeServerSupervisor.started_with is not None

        _FakeServerSupervisor.started_with = None
        (tmp_path / "env.yaml").write_text(yaml.safe_dump({"sandbox": {"docker": {}}}))
        planned_env = plan_benchmark("fixture_harbor", task_ids=["alpha"], work_dir=tmp_path / "work_env")
        with serve_benchmark("fixture_harbor", planned=planned_env):
            pass
        assert _FakeServerSupervisor.started_with is not None

    def test_serves_when_sandbox_is_supplied_in_overrides(self, harbor: Path, tmp_path: Path) -> None:
        planned = plan_benchmark(
            "fixture_harbor", task_ids=["alpha"], work_dir=tmp_path / "work", overrides={"sandbox": {"docker": {}}}
        )

        with serve_benchmark(
            "fixture_harbor",
            planned=planned,
            overrides={"sandbox": {"docker": {}}, "policy_base_url": "http://model/v1"},
        ):
            pass

        assert _FakeServerSupervisor.started_with is not None

    def test_refuses_serving_when_plan_sandbox_came_only_from_plan_overrides(
        self, harbor: Path, tmp_path: Path
    ) -> None:
        planned = plan_benchmark(
            "fixture_harbor", task_ids=["alpha"], work_dir=tmp_path / "work", overrides={"sandbox": {"docker": {}}}
        )

        with pytest.raises(ConfigError, match=r"No sandbox provider configured in `sandbox:`.*pass `sandbox`"):
            with serve_benchmark("fixture_harbor", planned=planned, overrides={"policy_base_url": "http://model/v1"}):
                pass
        assert _FakeServerSupervisor.started_with is None

    def test_refuses_serving_when_env_yaml_sandbox_is_removed_after_planning(
        self, harbor: Path, tmp_path: Path
    ) -> None:
        env_yaml = tmp_path / "env.yaml"
        env_yaml.write_text(yaml.safe_dump({"sandbox": {"docker": {}}}))
        planned = plan_benchmark("fixture_harbor", task_ids=["alpha"], work_dir=tmp_path / "work")
        env_yaml.unlink()

        with pytest.raises(ConfigError, match=r"No sandbox provider configured in `sandbox:`.*pass `sandbox`"):
            with serve_benchmark("fixture_harbor", planned=planned):
                pass
        assert _FakeServerSupervisor.started_with is None

    def test_refuses_serving_when_serve_overrides_clear_sandbox(self, harbor: Path, tmp_path: Path) -> None:
        planned = _plan(tmp_path / "work", ["alpha"])

        with pytest.raises(ConfigError, match=r"No sandbox provider configured in `sandbox:`"):
            with serve_benchmark("fixture_harbor", planned=planned, overrides={"sandbox": None}):
                pass
        assert _FakeServerSupervisor.started_with is None

    def test_serving_honors_overridden_sandbox_provider_block_name(self, harbor: Path, tmp_path: Path) -> None:
        planned = _plan(tmp_path / "work", ["alpha"])
        env_override = {
            "harbor_fixture_5fds_environment": {"environment_servers": {"harbor": {"sandbox_provider": "custom_sb"}}}
        }

        with pytest.raises(ConfigError, match=r"No sandbox provider configured in `custom_sb:`"):
            with serve_benchmark("fixture_harbor", planned=planned, overrides={"sandbox": None, **env_override}):
                pass
        assert _FakeServerSupervisor.started_with is None

        with serve_benchmark(
            "fixture_harbor",
            planned=planned,
            overrides={"sandbox": None, "custom_sb": {"docker": {}}, **env_override},
        ):
            pass
        assert _FakeServerSupervisor.started_with is not None

        _FakeServerSupervisor.started_with = None
        for bad_ref in (None, "", "   "):
            bad_override = {
                "harbor_fixture_5fds_environment": {"environment_servers": {"harbor": {"sandbox_provider": bad_ref}}}
            }
            with pytest.raises(ConfigError, match="must name a top-level sandbox block"):
                with serve_benchmark("fixture_harbor", planned=planned, overrides=bad_override):
                    pass
            assert _FakeServerSupervisor.started_with is None


def test_task_runner_takes_the_materialized_rows_of_a_harbor_plan(harbor: Path, tmp_path: Path) -> None:
    planned = _plan(tmp_path / "work", ["alpha"])

    runner = TaskRunner(planned.rows, registry_server=HEAD)

    assert runner.task_ids() == ["alpha"]
