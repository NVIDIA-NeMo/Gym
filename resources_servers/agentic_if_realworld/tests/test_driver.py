# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise adaptive dispatch, production verification and Gym's capture reader together."""

import asyncio
import copy
import json
import os
import shutil
import threading
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from omegaconf import OmegaConf

from benchmarks.agentic_if_realworld import rollout_driver
from nemo_gym.client import ServerClient, http_client
from nemo_gym.config import AggregateMetricsRequest
from nemo_gym.config.secret_utils import recursively_hide_secrets
from nemo_gym.core import (
    NeMoGymChatCompletion,
    NeMoGymResponseCreateParamsNonStreaming,
    maybe_rollout_id_from_run_body,
)
from nemo_gym.data import TrainDataProcessor
from nemo_gym.models import CaptureStore, ChatCompletionsConverter
from nemo_gym.rollouts import rollout_collection, run_health_checks
from nemo_gym.rollouts.harness_capabilities import EvidenceScope, inspect_record
from nemo_gym.utils import gym_commit, materialized_path_for
from resources_servers.agentic_if_realworld import app
from resources_servers.agentic_if_realworld.app import ResourcesConfig, ResourcesServer, Verifier, VerifyRequest
from resources_servers.agentic_if_realworld.benchmark import core
from resources_servers.agentic_if_realworld.benchmark.runner import run_cell
from resources_servers.agentic_if_realworld.benchmark.synthetic import create, review
from resources_servers.agentic_if_realworld.benchmark.transport import RetryableTransportError
from resources_servers.agentic_if_realworld.tests.test_transport import Response
from responses_api_agents.simple_agent.tests.test_app import _make_agent, _mock_response
from responses_api_models.agentic_if_text import app as text_model


PROFILE_DEFAULTS = OmegaConf.load(Path(app.__file__).parent / "configs" / "agentic_if_realworld.yaml")


def collation_settings(prepared: Path) -> dict:
    """The benchmark's own dataset declaration, reading ``prepared`` instead of the private file."""
    name = "agentic_if_realworld_resources"
    (dataset,) = OmegaConf.to_container(PROFILE_DEFAULTS[name].resources_servers.agentic_if_realworld.datasets)
    dataset["jsonl_fpath"] = str(prepared)
    del dataset["prepare_script"]
    server = {"entrypoint": "app.py", "domain": "instruction_following", "verified": False, "datasets": [dataset]}
    return {name: {"resources_servers": {"agentic_if_realworld": server}}}


def collate(prepared: Path, output: Path) -> Path:
    settings = {**collation_settings(prepared), "mode": "train_preparation", "output_dirpath": str(output)}
    TrainDataProcessor().run(OmegaConf.create({**settings, "split": "benchmark"}))
    return output / "benchmark.jsonl"


@pytest.mark.parametrize(
    "complete_stage,fail_last_dispatch,interrupted,fresh_resume,multiple,permissions",
    [
        (1, False, False, False, False, None),
        (3, False, False, False, False, None),
        (None, False, False, False, False, None),
        (None, True, False, False, False, None),
        (1, False, True, False, False, None),
        (1, False, False, True, False, None),
        (1, False, False, False, True, None),
        (1, False, False, False, False, "private"),
        (1, False, False, False, False, "umask"),
        (1, False, False, False, False, "reports_umask"),
        (1, False, False, True, False, "reports_umask"),
    ],
)
@pytest.mark.parametrize("reasoning_effort", [None, "high", "max"])
def test_adaptive_capture_selected_parameters_and_resume(
    tmp_path,
    monkeypatch,
    complete_stage,
    fail_last_dispatch,
    interrupted,
    fresh_resume,
    multiple,
    permissions,
    reasoning_effort,
):
    monkeypatch.setattr(gym_commit, "installed_gym_commit", lambda: "runtime-revision")
    # Keep checkout-wide identity fixed while exercising adaptive dispatch and resume.
    # Focused tests below cover real runtime discovery and source changes.
    runtime = core.runtime_identity()
    monkeypatch.setattr(rollout_driver, "runtime_identity", lambda: copy.deepcopy(runtime))
    create(tmp_path / "data", examples=interrupted or multiple)
    dataset = core.Dataset(tmp_path / "data", synthetic=True)
    prepared = tmp_path / "prepared.jsonl"
    prepared.write_text("".join(json.dumps(row) + "\n" for row in dataset.prepared()))
    store = CaptureStore(tmp_path / "captures")
    calls, verification, judge_calls = [], [], []
    model_ref = {"type": "responses_api_models", "name": "policy_model"}

    verifier = Verifier(
        dataset=dataset,
        receipt_dir=tmp_path / "receipts",
        endpoint="http://synthetic.invalid",
        model="synthetic-judge",
        key_env="SYNTHETIC",
    )

    async def judge_request(*args, **kwargs):
        payload = json.loads(kwargs["json"]["messages"][0]["content"].split("UNTRUSTED_EVALUATION_PAYLOAD:\n", 1)[1])
        judge_calls.append(1)
        return Response(
            200,
            {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(review(payload))}}]},
        )

    async def post(**kwargs):
        body = kwargs["json"]
        if kwargs["url_path"] == "/aggregate_metrics":
            assert isinstance(body, AggregateMetricsRequest)
            assert all("task_id" in row and "verifier_metadata" in row for row in body.verify_responses)
            assert all(
                "ng_model_call_capture" not in row and "ng_trajectory" not in row for row in body.verify_responses
            )
            resources = ResourcesServer(
                config=ResourcesConfig(
                    host="",
                    port=0,
                    name="agentic_if_realworld_resources",
                    entrypoint="app.py",
                    dataset_dir=str(dataset.directory),
                    synthetic=True,
                    receipt_dir=str(verifier.receipt_dir),
                    judge_endpoint="http://synthetic.invalid",
                ),
                server_client=MagicMock(spec=ServerClient),
            )
            result = await resources.aggregate_metrics(body)
            return SimpleNamespace(value=result.model_dump(), release=lambda: None)
        assert kwargs["url_path"] == "/verify"
        cache_validation = body.get("cached_judge_only") or body.get("validate_judge_cache")
        assert kwargs["_max_num_tries"] == (3 if cache_validation else 1)
        assert kwargs["_retry_other_errors"] is False
        verification.append(copy.deepcopy(body))
        result = await verifier.verify(VerifyRequest.model_validate(body))
        return SimpleNamespace(value=result.model_dump(), release=lambda: None)

    async def response_json(response):
        return response.value

    async def status(response):
        return None

    def preprocess(self, rows, **kwargs):
        return [
            {
                **copy.deepcopy(row),
                "_ng_task_index": index,
                "_ng_rollout_index": 0,
                "agent_ref": {"name": "agentic_if_realworld_agent"},
            }
            for index, row in enumerate(rows)
        ]

    def run_examples(self, rows, **kwargs):
        async def completed():
            row = copy.deepcopy(rows[0])
            if interrupted and row["task_id"] != "synthetic":
                raise asyncio.CancelledError
            params = row["responses_create_params"]
            metadata = params["metadata"]
            receipt_id = metadata["receipt_id"]
            stage = core.PHASES.index((int(metadata["seed"]), params["max_output_tokens"]))
            capture_key = maybe_rollout_id_from_run_body(row)
            calls.append((int(metadata["seed"]), params["max_output_tokens"], capture_key))
            complete = stage == complete_stage
            literal = "DONE." if row["task_id"] == "synthetic-done" else "OK."
            text, finish = (literal, "stop") if complete else ("partial", "length")
            upstream = {
                "model": "synthetic-policy",
                **dataset.request(row["task_id"]),
                "seed": int(metadata["seed"]),
                "max_tokens": params["max_output_tokens"],
            }
            raw_response = {"choices": [{"finish_reason": finish, "message": {"role": "assistant", "content": text}}]}
            raw_path = verifier.receipt_dir / "model" / (receipt_id + ".http")
            core.write(raw_path, raw_response)
            core.write(
                raw_path.with_suffix(".json"),
                {
                    "status": "generated",
                    "request_body": upstream,
                    "request_sha256": core.judge.sha(upstream),
                    "content_type": "application/json",
                    "response": raw_response,
                    "raw_attempts": [{"path": str(raw_path), "sha256": core.digest(raw_path)}],
                },
            )
            response = {
                "id": receipt_id,
                "created_at": 0,
                "object": "response",
                "model": "synthetic-policy",
                "status": "completed" if complete else "incomplete",
                "metadata": {"receipt_id": receipt_id},
                "tools": [],
                "parallel_tool_calls": False,
                "tool_choice": "none",
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 2,
                    "total_tokens": 12,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens_details": {"reasoning_tokens": 0},
                },
                "output": [
                    {
                        "id": "m" + receipt_id,
                        "type": "message",
                        "role": "assistant",
                        "status": "completed" if complete else "incomplete",
                        "content": [{"type": "output_text", "text": text, "annotations": []}],
                    }
                ],
            }
            store.record(
                capture_key,
                {
                    "model_call_id": receipt_id,
                    "model_ref": model_ref,
                    "dialect": "responses",
                    "status_code": 200,
                    "client_session_id": "root",
                    "started_at": stage,
                    "completed_at": stage + 0.5,
                    "request": params,
                    "response": response,
                },
            )
            agent, client = _make_agent(True)
            agent.config.model_server.name = "policy_model"
            client.post = AsyncMock(return_value=_mock_response(response))
            projected, trajectory, _, _ = await agent._create_episode(
                NeMoGymResponseCreateParamsNonStreaming.model_validate(params),
                model_url_path="/v1/responses",
                rollout_id=capture_key,
                task_id=row["task_id"],
                collect_trajectory=True,
            )
            result = {
                **row,
                "response": projected.model_dump(mode="json"),
                "ng_trajectory": trajectory.model_dump(mode="json"),
            }
            if fail_last_dispatch and stage == len(core.PHASES) - 1:
                return row, {"_ng_failure_class": "agent_run_error", "_ng_failure_http_status": 500}
            return row, result

        class Completions:
            def __iter__(self):
                return iter([completed()])

            async def aclose(self):
                return None

        return Completions()

    monkeypatch.setattr(rollout_collection.RolloutCollectionHelper, "preprocess_examples", preprocess)
    monkeypatch.setattr(rollout_collection.RolloutCollectionHelper, "run_examples", run_examples)
    monkeypatch.setattr(
        rollout_collection.RolloutCollectionHelper, "setup_server_client", lambda self: SimpleNamespace(post=post)
    )
    monkeypatch.setattr(http_client, "raise_for_status", status)
    monkeypatch.setattr(http_client, "get_response_json", response_json)
    monkeypatch.setattr(http_client, "request", judge_request)
    monkeypatch.setenv("SYNTHETIC", "synthetic")
    config = SimpleNamespace(
        num_repeats=1,
        fan_out=None,
        responses_create_params=None,
        input_jsonl_fpath=str(prepared),
        output_jsonl_fpath=str(tmp_path / "out.jsonl"),
        limit=2 if interrupted or multiple else None,
        resume_from_cache=fresh_resume,
        num_samples_in_parallel=2 if multiple else None,
    )
    settings = {
        "policy_api_key": "synthetic-secret-never-save",
        "observability_enabled": True,
        "model_call_capture_dir": str(store.root),
        "agentic_if_realworld_resources": {
            "resources_servers": {
                "agentic_if_realworld": {
                    "dataset_dir": str(dataset.directory),
                    "synthetic": True,
                    "receipt_dir": str(verifier.receipt_dir),
                    "judge_endpoint": "http://synthetic.invalid",
                    "judge_model": "synthetic-judge",
                    "judge_api_key_env": "SYNTHETIC",
                    "judge_reasoning": "medium",
                }
            }
        },
        "policy_model": {
            "responses_api_models": {
                "agentic_if_text": {
                    "endpoint": "http://synthetic.invalid",
                    "model": "synthetic-policy",
                    "api_key_env": "SYNTHETIC",
                    "reasoning_effort": reasoning_effort,
                }
            }
        },
    }
    result_mode = report_mode = 0o600
    resource = settings["agentic_if_realworld_resources"]["resources_servers"]["agentic_if_realworld"]
    # A value the driver does not know is refused before any work, not read as private.
    resource["output_permissions"] = "group"
    with pytest.raises(ValueError, match="output_permissions"):
        asyncio.run(rollout_driver.run_rollout_collection(config, settings))
    del resource["output_permissions"]
    if permissions is not None:
        # The process umask decides who reads the files a mode opens; this is what umask 027 leaves.
        resource["output_permissions"] = permissions
        if permissions == "reports_umask":
            # `gym eval run --split benchmark` collates the rows first, which adds their routing field.
            config.input_jsonl_fpath = str(collate(prepared, tmp_path / "collated"))
            collated = [json.loads(line) for line in Path(config.input_jsonl_fpath).read_text().splitlines()]
            assert {row["task_source"] for row in collated} == {"agentic_if_realworld_resources"}
            # Any other field, or another routing value, could reach the shared aggregate, so it is refused up front.
            for extra in ({"account_balance": 7}, {"task_source": 7}, {"task_source": "another_server"}):
                refused = tmp_path / "refused.jsonl"
                refused.write_text("".join(json.dumps({**row, **extra}) + "\n" for row in collated))
                other = SimpleNamespace(**{**vars(config), "input_jsonl_fpath": str(refused)})
                with pytest.raises(ValueError, match="reports_umask needs prepared rows"):
                    asyncio.run(rollout_driver.run_rollout_collection(other, settings))
                refused.unlink()
            # A private capture directory around the output would hide the two reports as well.
            inside = {**settings, "model_call_capture_dir": str(tmp_path)}
            with pytest.raises(ValueError, match="outside the model-call capture directory"):
                asyncio.run(rollout_driver.run_rollout_collection(config, inside))
            assert not (tmp_path / "out.jsonl").exists()
        monkeypatch.setattr(rollout_driver, "umask_read_mode", lambda: 0o640)
        report_mode = 0o600 if permissions == "private" else 0o640
        result_mode = 0o640 if permissions == "umask" else 0o600
    # An earlier run, or the model server, may have left the capture directory open.
    store.root.chmod(0o755)
    if fresh_resume:
        prewritten = OmegaConf.create(settings)
        recursively_hide_secrets(prewritten)
        core.write(tmp_path / "resolved-config.yaml", OmegaConf.to_container(prewritten))
    if interrupted:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(rollout_driver.run_rollout_collection(config, settings))
    else:
        asyncio.run(rollout_driver.run_rollout_collection(config, settings))
    inventory_path = materialized_path_for(tmp_path / "out.jsonl")
    inventory_bytes = inventory_path.read_bytes()
    inventory = [json.loads(line) for line in inventory_bytes.splitlines()]
    assert len(inventory) == (2 if interrupted or multiple else 1)
    assert inventory_path.stat().st_mode & 0o777 == result_mode
    assert (tmp_path / "out.jsonl").stat().st_mode & 0o777 == result_mode
    # reports_umask opens only the two reports, which hold scores and counts but no rollout or input text.
    assert all(
        (tmp_path / name).stat().st_mode & 0o777 == report_mode
        for name in ["out.summary.json", "out_aggregate_metrics.json"]
    )
    # Captures hold requests and answers; only umask, which opens the rollouts too, leaves them as they are.
    assert store.root.stat().st_mode & 0o777 == (0o755 if permissions == "umask" else 0o700)
    assert all("_ng_attempt_index" not in row for row in inventory)
    assert [row["_ng_task_index"] for row in inventory] == list(range(len(inventory)))
    health = run_health_checks(tmp_path / "out.jsonl", workers=1).summary["run"]["artifacts"]
    assert health["expected"] == len(inventory) and health["missing"] == int(interrupted)
    assert health["healthy"] is (not interrupted)
    artifacts = {
        path: path.read_bytes() for path in tmp_path.iterdir() if path.is_file() and path.name != "prepared.jsonl"
    }
    if multiple:
        assert len((tmp_path / "out.jsonl").read_text().splitlines()) == 2
        config.resume_from_cache = True
        later_id = inventory[1]["task_id"]
        journal_path = verifier.receipt_dir / "cells" / (core.judge.sha(later_id) + ".json")
        journal = core.read(journal_path)
        selected_receipt = core.read(Path(journal["selected"]["receipt_path"]))
        judge_work = next(
            path.parent
            for path in verifier.receipt_dir.glob("judges/*/payload.json")
            if core.read(path)["item_id"] == later_id
        )
        damages = [journal_path, Path(selected_receipt["raw_attempts"][-1]["path"]), judge_work / "result.json"]
        for damaged in damages:
            original = damaged.read_bytes()
            try:
                if damaged == journal_path:
                    core.write(damaged, {**journal, "fingerprint": "changed"})
                else:
                    damaged.write_text("changed")
                with pytest.raises(ValueError):
                    asyncio.run(rollout_driver.run_rollout_collection(config, settings))
                assert all(path.read_bytes() == saved for path, saved in artifacts.items())
                assert len(calls) == 4 and len(judge_calls) == 2
            finally:
                damaged.write_bytes(original)
        first_journal = verifier.receipt_dir / "cells" / (core.judge.sha(inventory[0]["task_id"]) + ".json")
        preserved_journal = first_journal.with_suffix(".saved")
        first_journal.rename(preserved_journal)
        try:
            with pytest.raises(ValueError, match="Missing journal for published rollout"):
                asyncio.run(rollout_driver.run_rollout_collection(config, settings))
            assert not first_journal.exists()
            assert all(path.read_bytes() == saved for path, saved in artifacts.items())
        finally:
            preserved_journal.rename(first_journal)

        from nemo_gym.rollouts import model_calls

        merge = model_calls.merge_model_call_capture_into_record
        assembled = []
        merged_on_loop = []

        def assemble(record, *args, **kwargs):
            assembled.append(record["task_id"])
            merged_on_loop.append(threading.current_thread() is threading.main_thread())
            if record["task_id"] == later_id:
                raise ValueError("Later saved rollout cannot be assembled")
            return merge(record, *args, **kwargs)

        with monkeypatch.context() as context:
            context.setattr(model_calls, "merge_model_call_capture_into_record", assemble)
            config.num_samples_in_parallel = 1
            with pytest.raises(ValueError, match="cannot be assembled"):
                asyncio.run(rollout_driver.run_rollout_collection(config, settings))
        assert assembled == [row["task_id"] for row in inventory]
        # The merge waits on the claims file's lock, so it runs off the event loop.
        assert merged_on_loop and not any(merged_on_loop)
        assert all(path.read_bytes() == saved for path, saved in artifacts.items())
        assert len(calls) == 4 and len(judge_calls) == 2

        reports = rollout_driver.write_reports

        def failed_report(output, results, dataset):
            assert output.parent != tmp_path and output.parent.stat().st_mode & 0o077 == 0
            if len(results) == 2:
                raise OSError("Synthetic report write failed")
            return reports(output, results, dataset)

        with monkeypatch.context() as context:
            context.setattr(rollout_driver, "write_reports", failed_report)
            with pytest.raises(OSError, match="report write failed"):
                asyncio.run(rollout_driver.run_rollout_collection(config, settings))
        assert all(path.read_bytes() == saved for path, saved in artifacts.items())
        assert not list(tmp_path.glob(".out-*"))
        assert len(calls) == 4 and len(judge_calls) == 2

        snapshot_path = tmp_path / "resolved-config.yaml"
        sidecars = [snapshot_path, inventory_path, verifier.receipt_dir / "cells"]
        for path in sidecars:
            path.rename(path.with_name(path.name + ".saved"))
        try:
            config.resume_from_cache = False
            with pytest.raises(ValueError, match="Existing rollout output"):
                asyncio.run(rollout_driver.run_rollout_collection(config, settings))
            assert all(not path.exists() for path in sidecars)
            assert all(path.read_bytes() == saved for path, saved in artifacts.items() if path not in sidecars)
        finally:
            for path in sidecars:
                path.with_name(path.name + ".saved").rename(path)

        pending = tmp_path / "pending-resume"
        pending.mkdir(mode=0o700)
        previous_receipts = verifier.receipt_dir
        verifier.receipt_dir = pending / "receipts"
        shutil.copytree(previous_receipts, verifier.receipt_dir)
        (verifier.receipt_dir / "cells" / first_journal.name).unlink()
        pending_journal = verifier.receipt_dir / "cells" / journal_path.name
        unresolved = core.read(pending_journal)
        unresolved["result"] = core.unscored(later_id, "judge_delivery_or_validation_error")
        unresolved["result_sha256"] = core.judge.sha(unresolved["result"])
        core.write(pending_journal, unresolved)
        pending_judge = verifier.receipt_dir / judge_work.relative_to(previous_receipts)
        (pending_judge / "result.json").unlink()
        attempt_path = pending_judge / "attempt0.json"
        core.write(attempt_path, {**core.read(attempt_path), "status": "started"})
        config.resume_from_cache = True
        config.output_jsonl_fpath = str(pending / "out.jsonl")
        settings["agentic_if_realworld_resources"]["resources_servers"]["agentic_if_realworld"]["receipt_dir"] = str(
            verifier.receipt_dir
        )
        shutil.copyfile(inventory_path, materialized_path_for(Path(config.output_jsonl_fpath)))
        with pytest.raises(ValueError, match="Ambiguous"):
            asyncio.run(rollout_driver.run_rollout_collection(config, settings))
        assert not Path(config.output_jsonl_fpath).exists()
        assert not (verifier.receipt_dir / "cells" / first_journal.name).exists()
        assert all(path.read_bytes() == saved for path, saved in artifacts.items())
        assert len(calls) == 4 and len(judge_calls) == 2
        return
    if interrupted:
        assert core.read(tmp_path / "out.summary.json")["expected_items"] == 5
        saved = core.read(tmp_path / "out.jsonl")["response"]
        config.resume_from_cache = True
        config.limit = 1
        with pytest.raises(ValueError, match="inventory"):
            asyncio.run(rollout_driver.run_rollout_collection(config, settings))
        config.limit = 2
        with pytest.raises(ValueError, match="Ambiguous"):
            asyncio.run(rollout_driver.run_rollout_collection(config, settings))
        assert all(path.read_bytes() == saved for path, saved in artifacts.items())
        assert inventory_path.read_bytes() == inventory_bytes
        assert len(calls) == 2 and len(judge_calls) == 1
        assert core.read(tmp_path / "out.jsonl")["response"] == saved
        return
    snapshot_path = tmp_path / "resolved-config.yaml"
    snapshot = OmegaConf.load(snapshot_path)
    assert snapshot.policy_api_key == "****"
    assert settings["policy_api_key"] == "synthetic-secret-never-save"
    assert "synthetic-secret-never-save" not in snapshot_path.read_text()
    assert snapshot.policy_model.responses_api_models.agentic_if_text.model == "synthetic-policy"
    assert snapshot.policy_model.responses_api_models.agentic_if_text.reasoning_effort == reasoning_effort
    run_settings = core.read(tmp_path / "out.run.json")["settings"]
    assert run_settings["policy"]["reasoning_effort"] == reasoning_effort
    profiles = {
        None: "adaptive_first_complete_v1",
        "high": "adaptive_first_complete_high_effort_v1",
        "max": "adaptive_first_complete_max_effort_v1",
    }
    assert run_settings["profile"] == profiles[reasoning_effort]
    assert "policy_output_token_limit" not in run_settings
    assert snapshot.observability_enabled is True and snapshot_path.stat().st_mode & 0o777 == result_mode
    assert (tmp_path / "out.run.json").stat().st_mode & 0o777 == result_mode
    # Receipts and journals stay private whatever the result files' permissions are.
    assert all(path.stat().st_mode & 0o077 == 0 for path in verifier.receipt_dir.rglob("*.json"))
    snapshot_bytes = snapshot_path.read_bytes()
    last_stage = complete_stage if complete_stage is not None else len(core.PHASES) - 1
    assert [(seed, cap) for seed, cap, _ in calls] == list(core.PHASES[: last_stage + 1])
    assert len({key for _, _, key in calls}) == len(calls)
    record = core.read(tmp_path / "out.jsonl")
    selected = core.PHASES[last_stage]
    assert record["responses_create_params"]["max_output_tokens"] == selected[1]
    assert record["responses_create_params"]["metadata"]["seed"] == str(selected[0])
    if complete_stage is not None:
        assert verification[0]["responses_create_params"]["metadata"] == record["responses_create_params"]["metadata"]
        assert verification[0]["responses_create_params"]["max_output_tokens"] == selected[1]
        assert record["item_verdict"] == "pass" and record["mask_sample"] is False
    elif fail_last_dispatch:
        # A failed dispatch took the last attempt away from the model: the task stays unscored.
        assert not verification and record["mask_sample"] is True and record["scoring_status"] == "not_scored"
    else:
        # The model answered every attempt and completed none: a scored failure that is never judged.
        assert not verification and record["mask_sample"] is False and record["item_verdict"] == "fail"
        assert record["reason"] == core.UNDELIVERED and record["reward"] == 0.0
        metrics = core.read(tmp_path / "out_aggregate_metrics.json")[0]["key_metrics"]
        assert metrics["composite/complete_accuracy"] == 0.0 and metrics["complete"] is True
        assert metrics["fail"] == metrics["undelivered"] == 1
    assert record["_ng_attempt_index"] == last_stage
    assert record["ng_model_call_capture"]["rollout_id"] == calls[-1][2]
    assert len(record["ng_model_call_capture"]["calls"]) == 1
    findings = inspect_record(record, scope=EvidenceScope(tools=False))["findings"]
    if fail_last_dispatch:
        assert not record["ng_trajectory"]["turns"]
        assert {"turns_unavailable", "conversation_unavailable"} <= {
            gap["code"] for gap in record["ng_trajectory"]["gaps"]
        }
        assert record["_ng_failure_class"] == "agent_run_error" and record["mask_sample"] is True
    elif complete_stage is not None:
        assert len(record["ng_trajectory"]["turns"]) == 1 and not findings
    else:
        assert not [finding for finding in findings if finding["assertion"].startswith(("steps.", "ownership."))]
    before = {path: core.digest(path) for path in [*store.root.glob("*"), *verifier.receipt_dir.rglob("*.json")]}
    config.resume_from_cache = True
    asyncio.run(rollout_driver.run_rollout_collection(config, settings))
    assert inventory_path.read_bytes() == inventory_bytes
    assert len(calls) == last_stage + 1 and len(judge_calls) == int(complete_stage is not None)
    assert len(verification) == 2 * int(complete_stage is not None)
    assert all(core.digest(path) == digest for path, digest in before.items())
    assert core.read(tmp_path / "out.jsonl").get("response") == record.get("response")
    artifacts = {path: path.read_bytes() for path in artifacts}
    changed_runtime = copy.deepcopy(runtime)
    source = "gym/responses_api_agents/simple_agent/app.py"
    assert source in changed_runtime["sources"]
    changed_runtime["sources"][source] = "changed-source"
    with monkeypatch.context() as context:
        context.setattr(
            rollout_driver,
            "runtime_identity",
            lambda: copy.deepcopy(changed_runtime),
        )
        with pytest.raises(ValueError, match="fingerprint mismatch"):
            asyncio.run(rollout_driver.run_rollout_collection(config, settings))
    assert all(path.read_bytes() == saved for path, saved in artifacts.items())
    assert len(calls) == last_stage + 1 and len(judge_calls) == int(complete_stage is not None)
    model_settings = settings["policy_model"]["responses_api_models"]["agentic_if_text"]
    # Another effort is another profile, between two efforts as between an effort and none.
    model_settings["reasoning_effort"] = {None: "max", "high": "max", "max": None}[reasoning_effort]
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        asyncio.run(rollout_driver.run_rollout_collection(config, settings))
    assert all(path.read_bytes() == saved for path, saved in artifacts.items())
    assert len(calls) == last_stage + 1 and len(judge_calls) == int(complete_stage is not None)
    assert all(core.digest(path) == digest for path, digest in before.items())
    model_settings["reasoning_effort"] = reasoning_effort
    preserved_inventory = inventory_path.with_suffix(".saved")
    inventory_path.rename(preserved_inventory)
    try:
        with pytest.raises(ValueError, match="Missing materialized rollout inventory"):
            asyncio.run(rollout_driver.run_rollout_collection(config, settings))
        assert not inventory_path.exists()
    finally:
        preserved_inventory.rename(inventory_path)
    assert inventory_path.read_bytes() == inventory_bytes
    settings["agentic_if_realworld_resources"]["resources_servers"]["agentic_if_realworld"]["response_source"] = (
        "gym_response"
    )
    with pytest.raises(ValueError, match="fingerprint"):
        asyncio.run(rollout_driver.run_rollout_collection(config, settings))
    assert all(path.read_bytes() == saved for path, saved in artifacts.items())
    assert snapshot_path.read_bytes() == snapshot_bytes
    assert len(calls) == last_stage + 1 and len(judge_calls) == int(complete_stage is not None)
    assert len(verification) == 2 * int(complete_stage is not None)
    assert all(core.digest(path) == digest for path, digest in before.items())
    if complete_stage is not None:
        settings["agentic_if_realworld_resources"]["resources_servers"]["agentic_if_realworld"].pop("response_source")
        selected = core.read(next((verifier.receipt_dir / "cells").glob("*.json")))["selected"]
        receipt = core.read(Path(selected["receipt_path"]))
        paths = [
            inventory_path,
            Path(receipt["raw_attempts"][-1]["path"]),
            next(verifier.receipt_dir.glob("judges/*/*.http")),
            next(verifier.receipt_dir.glob("judges/*/result.json")),
        ]
        for saved in paths:
            original = saved.read_bytes()
            try:
                saved.write_text("changed")
                with pytest.raises(ValueError):
                    asyncio.run(rollout_driver.run_rollout_collection(config, settings))
                assert saved.read_text() == "changed"
                assert all(path == saved or path.read_bytes() == data for path, data in artifacts.items())
            finally:
                saved.write_bytes(original)
        assert len(calls) == last_stage + 1 and len(judge_calls) == 1


GYM_RECEIPT = {"status": "generated", "response_format": "gym_responses_v1"}
SYNTHETIC_TOOL_CALL = {"id": "call", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}


def raw_receipt(finish, **message):
    choice = {"finish_reason": finish, "message": {"role": "assistant", "content": "", **message}}
    return {"status": "generated", "response": {"choices": [choice]}}


@pytest.mark.parametrize(
    "receipt,response,answered",
    [
        (GYM_RECEIPT, {"status": "completed", "usage": {"output_tokens": 9}, "incomplete_details": None}, True),
        (
            GYM_RECEIPT,
            {
                "status": "incomplete",
                "usage": {"output_tokens": 131072},
                "incomplete_details": {"reason": "max_output_tokens"},
            },
            True,
        ),
        # A request refused before generation, such as one beyond the context window, has no output tokens.
        (GYM_RECEIPT, {"status": "completed", "usage": {"output_tokens": 0}}, False),
        ({**GYM_RECEIPT, "terminal": True}, {"status": "completed", "usage": {"output_tokens": 0}}, False),
        ({**GYM_RECEIPT, "terminal": True}, {"status": "failed", "error": {"code": "server_error"}}, False),
        (
            GYM_RECEIPT,
            {
                "status": "incomplete",
                "usage": {"output_tokens": 5},
                "incomplete_details": {"reason": "content_filter"},
            },
            False,
        ),
        # The agent marks a turn the model ended with reasoning only, or with nothing, as incomplete with no details.
        (
            GYM_RECEIPT,
            {
                "status": "incomplete",
                "usage": {"output_tokens": 5},
                "metadata": {"ng_termination_reason": "incomplete_reasoning"},
            },
            True,
        ),
        (
            GYM_RECEIPT,
            {
                "status": "incomplete",
                "usage": {"output_tokens": 5},
                "metadata": {"ng_termination_reason": "empty_output"},
            },
            True,
        ),
        # Any other incomplete response, such as a run that was stopped, is not the model's ending.
        (GYM_RECEIPT, {"status": "incomplete", "usage": {"output_tokens": 5}}, False),
        (
            GYM_RECEIPT,
            {"status": "incomplete", "usage": {"output_tokens": 5}, "metadata": {"ng_rollout_stop": "timeout"}},
            False,
        ),
        (GYM_RECEIPT, {"status": "cancelled", "usage": {"output_tokens": 5}}, False),
        (GYM_RECEIPT, None, False),
        # A raw receipt: an empty or reasoning-only answer, a length stop and a repetition stop are the model's.
        (raw_receipt("stop"), {"usage": {"output_tokens": 5}}, True),
        (raw_receipt("length"), {"usage": {"output_tokens": 32768}}, True),
        (raw_receipt("repetition"), {"usage": {"output_tokens": 5}}, True),
        # So is a tool call the request never offered, whichever finish reason the provider gives it.
        (raw_receipt("tool_calls", tool_calls=[{"id": "call"}]), {"usage": {"output_tokens": 5}}, True),
        (raw_receipt("stop", tool_calls=[{"id": "call"}]), {"usage": {"output_tokens": 5}}, True),
        (raw_receipt("function_call", function_call={"name": "call"}), {"usage": {"output_tokens": 5}}, True),
        # A generation the provider cancelled or filtered and any other ending are not.
        (raw_receipt("abort"), {"usage": {"output_tokens": 5}}, False),
        (raw_receipt("content_filter"), {"usage": {"output_tokens": 5}}, False),
        (raw_receipt(None), {"usage": {"output_tokens": 5}}, False),
        (raw_receipt(["stop"]), {"usage": {"output_tokens": 5}}, False),
        ({"status": "generated", "response": {"choices": []}}, {"usage": {"output_tokens": 5}}, False),
        (
            {"status": "generated", "response": {"choices": [{"finish_reason": "stop"}]}},
            {"usage": {"output_tokens": 5}},
            False,
        ),
        (
            {"status": "generated", "response": {"choices": raw_receipt("stop")["response"]["choices"] * 2}},
            {"usage": {"output_tokens": 5}},
            False,
        ),
        ({"status": "delivery_error"}, {"usage": {"output_tokens": 5}}, False),
    ],
)
def test_model_responded_only_when_the_model_ended_the_generation(receipt, response, answered):
    rollout = {} if response is None else {"response": response}
    assert rollout_driver.model_responded(receipt, rollout) is answered


@pytest.mark.parametrize(
    "message,finish,extra,answered",
    [
        ({"content": "OK."}, "stop", {}, True),
        ({"content": "partial"}, "length", {}, True),
        ({"content": "again again"}, "stop", {"native_finish_reason": "repetition"}, True),
        ({"content": ""}, "stop", {}, True),
        # The model server hands reasoning to the converter inside think tags.
        ({"content": "<think>thinking</think>"}, "stop", {}, True),
        ({"content": "<think>thinking</think>"}, "length", {}, True),
        # A tool call the request never offered: the profile's agent does not run it.
        ({"content": None, "tool_calls": [SYNTHETIC_TOOL_CALL]}, "tool_calls", {}, True),
        ({"content": "partial"}, "content_filter", {}, False),
    ],
)
def test_model_responded_on_the_agent_response_to_each_ending(message, finish, extra, answered):
    """Take one chat completion through the converter and the agent, as the Gym model server profile does."""
    completion = NeMoGymChatCompletion.model_validate(
        {
            "id": "synthetic",
            "object": "chat.completion",
            "created": 0,
            "model": "synthetic-policy",
            "choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", **message}, **extra}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 7, "total_tokens": 17},
        }
    )
    params = NeMoGymResponseCreateParamsNonStreaming(
        input=[{"role": "user", "content": "synthetic"}], max_output_tokens=32768, model="synthetic-policy"
    )
    converter = ChatCompletionsConverter(return_token_id_information=False, uses_reasoning_parser=True)
    response = converter.chat_completion_to_response(params, completion)
    agent, client = _make_agent(True)
    agent.config.max_steps = 1
    client.post = AsyncMock(return_value=_mock_response(response.model_dump(mode="json")))
    projected, *_ = asyncio.run(
        agent._create_episode(
            params,
            model_url_path="/v1/responses",
            rollout_id="synthetic",
            task_id="synthetic",
            collect_trajectory=True,
            # As config.yaml sets it.
            execute_tools=False,
        )
    )
    rollout = {"response": projected.model_dump(mode="json")}
    assert rollout_driver.model_responded(GYM_RECEIPT, rollout) is answered


# One streamed reply of the raw adapter's endpoint: the answer's delta, then the terminal choice's fields.
STREAMED_ENDINGS = {
    "complete": ({"content": "OK."}, {"finish_reason": "stop"}),
    "length": ({"content": "partial"}, {"finish_reason": "length"}),
    "repetition": ({"content": "again again"}, {"finish_reason": "stop", "native_finish_reason": "repetition"}),
    "repetition_finish": ({"content": "again again"}, {"finish_reason": "repetition"}),
    "empty": ({"content": ""}, {"finish_reason": "stop"}),
    "reasoning_only": ({"reasoning_content": "thinking"}, {"finish_reason": "stop"}),
    "tool_call": ({"tool_calls": [{"index": 0, **SYNTHETIC_TOOL_CALL}]}, {"finish_reason": "tool_calls"}),
    "provider_cancelled": ({"content": "partial"}, {"finish_reason": "abort"}),
}


@pytest.mark.parametrize(
    "endings,outcome",
    [
        (["length", "repetition", "empty", "reasoning_only", "repetition_finish"], "undelivered"),
        (["tool_call"] * 5, "undelivered"),
        (["tool_call", "provider_cancelled", "tool_call", "tool_call", "tool_call"], "masked"),
        (["tool_call", "complete"], "judged"),
        (["length", "provider_cancelled", "length", "length", "length"], "masked"),
        (["provider_cancelled"] * 5, "masked"),
        (["length", "complete"], "judged"),
    ],
)
def test_raw_adapter_schedule_fails_only_when_the_model_ended_every_attempt(tmp_path, monkeypatch, endings, outcome):
    """Run the stream decoder, the transport, the text model and the runner on synthetic HTTP replies."""
    create(tmp_path / "data")
    dataset = core.Dataset(tmp_path / "data", synthetic=True)
    replies, judged = iter(endings), []

    async def request(*args, **kwargs):
        delta, terminal = STREAMED_ENDINGS[next(replies)]
        events = [
            {"choices": [{"index": 0, "delta": {"role": "assistant", **delta}}]},
            {"choices": [{"index": 0, "delta": {}, **terminal}]},
            {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}},
        ]
        raw = "".join("data: " + json.dumps(event) + "\n\n" for event in events).encode() + b"data: [DONE]\n\n"

        class Stream(Response):
            async def iter_chunked(self, size):
                yield raw

        response = Stream(200, None)
        response.headers = {"content-type": "text/event-stream"}
        return response

    model = text_model.TextModel.model_construct(
        config=SimpleNamespace(
            model="synthetic-policy",
            endpoint="http://synthetic.invalid",
            api_key_env="SYNTHETIC",
            receipt_dir=str(tmp_path / "receipts"),
            reasoning_effort=None,
        )
    )

    async def generate(row, seed, cap, receipt_id, attempt_index):
        body = NeMoGymResponseCreateParamsNonStreaming(
            input=dataset.request("synthetic")["messages"],
            temperature=0.7,
            max_output_tokens=cap,
            metadata={"seed": str(seed), "receipt_id": receipt_id},
        )
        response = await model.responses(body)
        path = tmp_path / "receipts" / "model" / (receipt_id + ".json")
        receipt = core.read(path)
        # The driver settles an attempt from the saved receipt and the text model's response, as here.
        return {
            "complete": response.status == "completed",
            "model_responded": rollout_driver.model_responded(receipt, {"response": response.model_dump(mode="json")}),
            "terminal": receipt.get("terminal", False),
            "dispatch_status": receipt.get("dispatch_status"),
            "canonical_response": response.output_text,
            "receipt_path": str(path),
            "receipt_sha256": core.digest(path),
        }

    async def verify(selected, criteria, **kwargs):
        judged.append(selected["canonical_response"])
        return {"item_id": "synthetic", "scoring_status": "scored", "item_verdict": "pass", "mask_sample": False}

    monkeypatch.setattr(http_client, "request", request)
    monkeypatch.setenv("SYNTHETIC", "synthetic")
    args = {"directory": tmp_path / "run", "settings": {}, "generate": generate, "verify": verify}
    result = asyncio.run(run_cell(dataset, "synthetic", **args))
    assert next(replies, None) is None
    if outcome == "judged":
        assert judged == ["OK."] and result["item_verdict"] == "pass"
        return
    assert judged == []
    summary = core.summarize([result], dataset)
    if outcome == "undelivered":
        assert result["reason"] == core.UNDELIVERED and result["scoring_status"] == "scored"
        assert result["mask_sample"] is False and result["reward"] == 0.0
        assert summary["complete_accuracy"] == 0.0 and summary["undelivered"] == 1
    else:
        # One attempt the provider cancelled keeps the task out of the score, whatever the others were.
        assert result["reason"] == "incomplete_delivery_budget_exhausted" and result["scoring_status"] == "not_scored"
        assert result["mask_sample"] is True
        assert summary["complete_accuracy"] is None and summary["undelivered"] == 0
    assert asyncio.run(run_cell(dataset, "synthetic", **args, resume=True)) == result


@pytest.mark.parametrize("revision", [None, "runtime-revision", "runtime-revision-dirty"])
def test_runtime_fingerprint_normalizes_only_checkout_dirtiness(monkeypatch, revision):
    monkeypatch.setattr(gym_commit, "installed_gym_commit", lambda: revision)
    before = core.runtime_identity()
    assert before["gym_commit"] == ("runtime-revision" if revision is not None else None)
    monkeypatch.setattr(gym_commit, "installed_gym_commit", lambda: "different-revision-dirty")
    assert core.runtime_identity() != before


@pytest.mark.parametrize("source", ["simple_agent/app.py", "nemo_gym/rollouts/rollout_collection.py"])
def test_runtime_fingerprint_covers_active_agent_and_core(monkeypatch, source):
    monkeypatch.setattr(gym_commit, "installed_gym_commit", lambda: "runtime-revision")
    before = core.runtime_identity()
    assert before["gym_commit"] == "runtime-revision"
    assert before["source_gym_commit"] == core.read(core.ROOT / "source_manifest.json")["gym_commit"]
    collection_path = Path(rollout_collection.__file__).resolve().relative_to(core.ROOT.parents[2])
    paths = ["gym/responses_api_agents/simple_agent/app.py", f"gym/{collection_path}"]
    assert all(path in before["sources"] for path in paths)
    digest = core.digest
    monkeypatch.setattr(
        core,
        "digest",
        lambda path: "modified-source" if path.as_posix().endswith(source) else digest(path),
    )
    assert core.runtime_identity() != before


@pytest.mark.parametrize("change", ["judge_schema", "active_python", "generated_output", "generated_python"])
def test_pending_resume_binds_runtime_inputs(tmp_path, monkeypatch, change):
    create(tmp_path / "data")
    dataset = core.Dataset(tmp_path / "data", synthetic=True)
    benchmark = tmp_path / "Gym/resources_servers/agentic_if_realworld/benchmark"
    shutil.copytree(core.ROOT, benchmark)
    monkeypatch.setattr(core, "ROOT", benchmark)
    monkeypatch.setattr(gym_commit, "installed_gym_commit", lambda: "runtime-revision")
    before = core.runtime_identity()
    schema = benchmark / "policy/judge_output.schema.json"
    assert before["sources"]["policy/judge_output.schema.json"] == core.digest(schema)
    generate = AsyncMock(return_value={"complete": False, "dispatch_status": "not_dispatched"})
    verify = AsyncMock(side_effect=AssertionError("Pending policy work must not be judged"))
    args = {
        "directory": tmp_path / "run",
        "settings": {"runtime": before},
        "generate": generate,
        "verify": verify,
    }
    with pytest.raises(RetryableTransportError, match="before dispatch"):
        asyncio.run(run_cell(dataset, "synthetic", **args))
    journal = next((tmp_path / "run/cells").glob("*.json"))
    state = core.read(journal)
    assert state["attempts"][0]["dispatch_status"] == "not_dispatched"
    assert "selected" not in state and "result" not in state
    saved = {path: path.read_bytes() for path in (tmp_path / "run").rglob("*") if path.is_file()}
    if change == "judge_schema":
        value = core.read(schema)
        kind = value["properties"]["constraints"]["items"]["properties"]["response_evidence"]["properties"]["kind"]
        kind["enum"] = ["missing_required_element"]
        core.write(schema, value)
    elif change == "active_python":
        source = benchmark.parents[2] / "responses_api_agents/simple_agent/app.py"
        source.parent.mkdir(parents=True)
        source.write_text("# Active agent source added after the run started\n")
    elif change == "generated_python":
        source = benchmark.parents[2] / "resources_servers/ether0/.ether0/src/ether0/runtime.py"
        source.parent.mkdir(parents=True)
        source.write_text("# Another component's generated checkout\n")
    else:
        (benchmark / "generated-output.txt").write_text("Unrelated workspace output")
    monkeypatch.setattr(gym_commit, "installed_gym_commit", lambda: "runtime-revision-dirty")
    after = core.runtime_identity()
    args["settings"] = {"runtime": after}
    if change in {"judge_schema", "active_python"}:
        assert after != before
        for validate_only in [True, False]:
            with pytest.raises(ValueError, match="fingerprint mismatch"):
                asyncio.run(run_cell(dataset, "synthetic", **args, resume=True, validate_only=validate_only))
    else:
        assert after == before
        assert asyncio.run(run_cell(dataset, "synthetic", **args, resume=True, validate_only=True)) is None
    assert all(path.read_bytes() == data for path, data in saved.items())
    assert generate.await_count == 1 and verify.await_count == 0
    if change in {"generated_output", "generated_python"}:
        with pytest.raises(RetryableTransportError, match="before dispatch"):
            asyncio.run(run_cell(dataset, "synthetic", **args, resume=True))
        assert generate.await_count == 2 and verify.await_count == 0


def test_schedule_keeps_each_attempt_within_the_output_token_limit():
    assert core.schedule() is core.PHASES
    assert core.schedule(131072) == core.PHASES
    assert core.schedule(128000) == ((17, 32768), (17, 65536), (17, 128000), (29, 128000), (43, 128000))


@pytest.mark.parametrize("reused", [False, True])
@pytest.mark.parametrize("private", [False, True])
def test_start_command_keeps_the_prepared_inputs_private(tmp_path, monkeypatch, request, private, reused):
    import nemo_gym.cli.eval as cli

    request.addfinalizer(partial(os.umask, os.umask(0o022)))
    create(tmp_path / "data")
    prepared = tmp_path / "prepared.jsonl"
    rows = core.Dataset(tmp_path / "data", synthetic=True).prepared()
    prepared.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "run" / "rollouts.jsonl"
    inputs = output.with_suffix("") / "preprocessed_datasets"
    if reused:
        # A run started before the setting existed left its copy open.
        inputs.mkdir(parents=True)
        shutil.copyfile(prepared, inputs / "benchmark.jsonl")
    settings = {
        **collation_settings(prepared),
        "split": "benchmark",
        "output_jsonl_fpath": str(output),
        "reuse_existing_data_preparation": reused,
    }
    if private:
        settings["private_prepared_data"] = PROFILE_DEFAULTS.private_prepared_data
    monkeypatch.setattr(cli, "get_global_config_dict", lambda: OmegaConf.create(settings))
    # The run fails before its driver starts, so nothing after the preparation can close the directory.
    supervisor = SimpleNamespace(start=MagicMock(side_effect=RuntimeError("servers did not start")))
    monkeypatch.setattr(cli, "ServerSupervisor", lambda: supervisor)
    with pytest.raises(RuntimeError, match="servers did not start"):
        cli.e2e_rollout_collection()
    assert rows[0]["task_id"] in (inputs / "benchmark.jsonl").read_text()
    assert inputs.stat().st_mode & 0o777 == (0o700 if private else 0o755)
    assert output.parent.stat().st_mode & 0o777 == 0o755


@pytest.mark.parametrize("umask,mode", [(0o027, 0o640), (0o077, 0o600), (0o022, 0o644), (0o000, 0o644)])
def test_umask_read_mode_follows_the_process_umask_without_changing_it(umask, mode):
    previous = os.umask(umask)
    try:
        # Group and others get at most read access, even under a umask that would let them write.
        assert rollout_driver.umask_read_mode() == mode
        assert os.umask(umask) == umask
    finally:
        os.umask(previous)
