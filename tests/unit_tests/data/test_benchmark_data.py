# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`gym eval run` inputs given by link: a task id file (`--task-ids-file`) and the benchmark's prepared data and
media (`--benchmark-data`, `--benchmark-media`)."""

import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path
from unittest.mock import patch

import pytest
from omegaconf import OmegaConf
from pydantic import ValidationError
from pytest import MonkeyPatch
from yaml import safe_load

import nemo_gym.cli.main as cli_main
from nemo_gym.cli.eval import apply_benchmark_data
from nemo_gym.cli.main import main
from nemo_gym.config.config_types import ConfigError
from nemo_gym.data.remote_inputs import FetchedInput
from nemo_gym.rollouts.rollout_collection import RolloutCollectionConfig, _task_selection


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _dispatch_for(monkeypatch: MonkeyPatch, argv: list[str]) -> list[str]:
    captured: dict = {}
    monkeypatch.setattr(cli_main, "dispatch", lambda target, overrides: captured.update(t=target, o=overrides))
    monkeypatch.setattr(sys, "argv", ["gym", *argv])
    main()
    return captured["o"]


class TestCliFlags:
    def test_file_and_data_flags(self, monkeypatch: MonkeyPatch) -> None:
        argv = ["eval", "run", "--task-ids-file", "https://host/ids.txt"]
        argv += ["--benchmark-data", "ngc://org/team/data:v1/rows.jsonl", "--benchmark-media", "clips.tar"]

        overrides = _dispatch_for(monkeypatch, argv)

        assert {
            "+task_ids_fpath='https://host/ids.txt'",
            "+benchmark_data.jsonl='ngc://org/team/data:v1/rows.jsonl'",
            "+benchmark_data.media='clips.tar'",
        } <= set(overrides)


class TestTaskIdsFile:
    def _config(self, tmp_path: Path, **extra: object) -> RolloutCollectionConfig:
        return RolloutCollectionConfig.model_validate(
            {
                "agent_name": "agent",
                "input_jsonl_fpath": str(tmp_path / "in.jsonl"),
                "output_jsonl_fpath": str(tmp_path / "out" / "rollouts.jsonl"),
                **extra,
            }
        )

    def test_a_remote_file_is_downloaded_and_keeps_its_link_as_the_source(self, tmp_path: Path) -> None:
        local = tmp_path / "dl" / "ids.txt"
        local.parent.mkdir()
        local.write_text("# a subset\nsample-set:4\nsample-set:9\n")
        config = self._config(tmp_path, task_ids_fpath="ngc://org/team/subsets:v1/ids.txt")

        with patch(
            "nemo_gym.rollouts.rollout_collection.fetch_input",
            return_value=FetchedInput(source="ngc://org/team/subsets:v1/ids.txt", path=local, sha256="0" * 64),
        ) as fetch:
            selection = _task_selection(config)

        assert selection.task_ids == ["sample-set:4", "sample-set:9"]
        assert selection.source == "ngc://org/team/subsets:v1/ids.txt"
        # Downloaded beside the output by default.
        assert fetch.call_args.kwargs["cache_dir"] == (tmp_path / "out" / "remote_inputs").absolute()

    def test_a_pinned_local_file_must_match(self, tmp_path: Path) -> None:
        ids = tmp_path / "ids.txt"
        ids.write_text("a\nb\n")

        assert _task_selection(
            self._config(tmp_path, task_ids_fpath=str(ids), task_ids_fpath_sha256=_sha(ids.read_bytes()))
        ).task_ids == ["a", "b"]
        with pytest.raises(ConfigError, match="expected"):
            _task_selection(self._config(tmp_path, task_ids_fpath=str(ids), task_ids_fpath_sha256="f" * 64))

    def test_an_unpinned_local_file_is_read_as_before(self, tmp_path: Path) -> None:
        ids = tmp_path / "ids.txt"
        ids.write_text("a\n")

        with patch("nemo_gym.rollouts.rollout_collection.fetch_input") as fetch:
            selection = _task_selection(self._config(tmp_path, task_ids_fpath=str(ids)))

        fetch.assert_not_called()
        assert (selection.task_ids, selection.source) == (["a"], str(ids))

    def test_a_pin_needs_a_file(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="task_ids_fpath_sha256 pins task_ids_fpath"):
            self._config(tmp_path, task_ids=["a"], task_ids_fpath_sha256="f" * 64)


def _tar(path: Path, files: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


class TestBenchmarkData:
    def _config(self, tmp_path: Path, **extra: object):
        prepared = tmp_path / "benchmark.jsonl"
        prepared.write_text(json.dumps({"task_id": "a"}) + "\n")
        dataset = {"name": "fake_bench", "type": "benchmark", "jsonl_fpath": str(prepared)}
        config = {
            "fake_agent": {"responses_api_agents": {"simple_agent": {"datasets": [dataset]}}},
            "policy_model": {"responses_api_models": {"vllm_model": {"entrypoint": "app.py"}}},
        }
        return OmegaConf.create({**safe_load(json.dumps(config)), **extra})

    def test_the_benchmark_runs_on_the_given_file(self, tmp_path: Path) -> None:
        hosted = tmp_path / "hosted" / "subset.jsonl"
        hosted.parent.mkdir()
        hosted.write_text(json.dumps({"task_id": "z"}) + "\n")
        config = self._config(tmp_path, benchmark_data={"jsonl": str(hosted)})

        apply_benchmark_data(config, tmp_path / "cache")

        assert config.fake_agent.responses_api_agents.simple_agent.datasets[0].jsonl_fpath == str(hosted)
        # The resolved config records the sha256 of what ran.
        assert config.benchmark_data.jsonl_sha256 == _sha(hosted.read_bytes())

    def test_a_pinned_file_must_match(self, tmp_path: Path) -> None:
        hosted = tmp_path / "subset.jsonl"
        hosted.write_text("{}\n")
        config = self._config(tmp_path, benchmark_data={"jsonl": str(hosted), "jsonl_sha256": "f" * 64})

        with pytest.raises(ConfigError, match="expected"):
            apply_benchmark_data(config, tmp_path / "cache")

    def test_media_is_extracted_and_becomes_the_image_root(self, tmp_path: Path) -> None:
        archive = _tar(tmp_path / "media.tar", {"video_1.mp4": b"v1", "video_2.mp4": b"v2", "images/a.png": b"p"})
        config = self._config(tmp_path, benchmark_data={"media": str(archive)})

        apply_benchmark_data(config, tmp_path / "cache")

        model = config.policy_model.responses_api_models.vllm_model
        assert (Path(model.image_root) / "video_2.mp4").read_bytes() == b"v2"
        assert not hasattr(model, "video_root")
        assert (Path(model.image_root) / "images" / "a.png").read_bytes() == b"p"
        assert config.benchmark_data.media_sha256 == _sha(archive.read_bytes())

    def test_paths_handed_to_servers_are_absolute(self, tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
        archive = _tar(tmp_path / "clips.tar", {"video_1.mp4": b"v1"})
        hosted = tmp_path / "subset.jsonl"
        hosted.write_text("{}\n")
        config = self._config(tmp_path, benchmark_data={"jsonl": str(hosted), "media": str(archive)})
        monkeypatch.chdir(tmp_path)

        # A relative cache dir, as `remote_inputs` beside a relative --output gives.
        apply_benchmark_data(config, Path("results") / "remote_inputs")

        assert Path(config.policy_model.responses_api_models.vllm_model.image_root).is_absolute()
        assert Path(config.fake_agent.responses_api_agents.simple_agent.datasets[0].jsonl_fpath).is_absolute()

    def test_media_conflicts_with_another_image_root(self, tmp_path: Path) -> None:
        archive = _tar(tmp_path / "media.tar", {"images/a.png": b"p"})
        config = self._config(tmp_path, benchmark_data={"media": str(archive)})
        config.policy_model.responses_api_models.vllm_model.image_root = "/elsewhere"

        with pytest.raises(ConfigError, match="image_root is set to /elsewhere"):
            apply_benchmark_data(config, tmp_path / "cache")

    def test_media_needs_a_vllm_model(self, tmp_path: Path) -> None:
        archive = _tar(tmp_path / "clips.tar", {"video_1.mp4": b"v1"})
        config = self._config(tmp_path, benchmark_data={"media": str(archive)})
        del config["policy_model"]

        with pytest.raises(ConfigError, match="none is configured"):
            apply_benchmark_data(config, tmp_path / "cache")

    def test_data_replaces_exactly_one_benchmark(self, tmp_path: Path) -> None:
        config = self._config(tmp_path, benchmark_data={"jsonl": str(tmp_path / "benchmark.jsonl")})
        agent = config.fake_agent.responses_api_agents.simple_agent
        agent.datasets.append({**agent.datasets[0], "name": "other_bench"})

        with pytest.raises(ConfigError, match="declares 2"):
            apply_benchmark_data(config, tmp_path / "cache")

    def test_unknown_settings_are_refused(self, tmp_path: Path) -> None:
        config = self._config(tmp_path, benchmark_data={"jsonl_path": "x"})

        with pytest.raises(ValidationError):
            apply_benchmark_data(config, tmp_path / "cache")

    def test_nothing_changes_without_benchmark_data(self, tmp_path: Path) -> None:
        config = self._config(tmp_path)
        before = OmegaConf.to_container(config)

        apply_benchmark_data(config, tmp_path / "cache")

        assert OmegaConf.to_container(config) == before
