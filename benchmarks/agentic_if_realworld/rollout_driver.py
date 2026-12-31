# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gym external-rollout-driver: standard agent, frozen adaptive delivery, separate verification."""

import asyncio
import copy
import fcntl
import json
import logging
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from nemo_gym.client import ServerClient
from nemo_gym.config import (
    ATTEMPT_INDEX_KEY_NAME,
    TASK_SOURCE_KEY_NAME,
    AggregateMetrics,
    AggregateMetricsRequest,
)
from nemo_gym.core import JUDGE_FAILED, MODEL_REQUEST_ERROR, FailureBoundary, FailureReportRow
from nemo_gym.core.failure_kinds import PROVIDER_CREDENTIALS_REJECTED
from nemo_gym.trajectory import NG_AGENT_OBSERVATIONS_KEY, NG_TRAJECTORY_KEY
from nemo_gym.verification import judge_provider_stopped
from resources_servers.agentic_if_realworld.benchmark.core import (
    PHASES,
    REASONING_EFFORTS,
    Dataset,
    digest,
    endpoint_error,
    indexed,
    judge,
    read,
    runtime_identity,
    schedule,
    source_preflight,
    summarize,
    write,
)
from resources_servers.agentic_if_realworld.benchmark.registry import private_path
from resources_servers.agentic_if_realworld.benchmark.runner import run_cell
from resources_servers.agentic_if_realworld.benchmark.scoring import validate_judge_config
from resources_servers.agentic_if_realworld.benchmark.transport import (
    RetryableTransportError,
    delivered,
    gym_response_completion,
)


LOGGER = logging.getLogger(__name__)


class DeferredJudgeError(RetryableTransportError):
    """The selected answer is journaled and its judge request can be retried."""

    failure_kind = JUDGE_FAILED


class PolicyEndpointOutage(RetryableTransportError):
    """The policy endpoint failed every attempt of a task: no further task starts, and a resume takes the rest."""

    failure_kind = MODEL_REQUEST_ERROR


async def run_rollout_collection(rollout_collection_config, global_config_dict) -> None:
    from aiohttp import ClientResponseError
    from omegaconf import OmegaConf

    from nemo_gym.client import get_response_json, raise_for_status
    from nemo_gym.config.secret_utils import recursively_hide_secrets
    from nemo_gym.core import maybe_rollout_id_from_run_body
    from nemo_gym.rollouts import (
        RolloutCollectionHelper,
        await_model_call_capture_quiescence,
        merge_model_call_capture_into_record,
        model_call_capture_dirs_from_config,
    )
    from nemo_gym.rollouts.trajectory_builder import _attach_trajectory_record
    from nemo_gym.utils import materialized_path_for

    config = rollout_collection_config
    if config.num_repeats != 1 or config.fan_out or config.responses_create_params:
        raise ValueError("Frozen benchmark prohibits repeats, fan-out, or prompt/sampling overrides")
    resource = global_config_dict["agentic_if_realworld_resources"]["resources_servers"]["agentic_if_realworld"]
    validate_judge_config(resource["judge_endpoint"], resource["judge_model"])
    if not os.environ.get(resource["judge_api_key_env"]):
        raise ValueError(f"{resource['judge_api_key_env']} is not set")
    models = global_config_dict["policy_model"]["responses_api_models"]
    if len(models) != 1:
        raise ValueError("Select one policy model server")
    model_type, model = next(iter(models.items()))
    raw_receipt = model_type == "agentic_if_text"
    if not raw_receipt and model_type != "vllm_model":
        raise ValueError("The seeded adaptive profile requires vllm_model; use native.yaml for other clients")
    if not raw_receipt and resource.get("response_source") != "gym_response":
        raise ValueError("Standard model clients require response_source=gym_response")
    if not raw_receipt:
        agent = global_config_dict["agentic_if_realworld_agent"]["responses_api_agents"]["simple_agent"]
        if (
            model.get("max_num_tries") != 1
            or model.get("refit_output_budget_to_window", True)
            or model.get("refit_output_budget_to_prompt", False)
            or model.get("sampling_overrides")
            or agent.get("max_model_retries", 2) != 0
        ):
            raise ValueError(
                "Adaptive delivery requires single-attempt policy calls without budget refitting or sampling overrides"
            )
    if raw_receipt:
        reasoning_effort = model.get("reasoning_effort")
    else:
        # A vLLM chat template reads the effort from chat_template_kwargs; an endpoint that refuses that field
        # reads the request's own reasoning_effort, which the model server sends from extra_body.
        template_effort = (model.get("chat_template_kwargs") or {}).get("reasoning_effort")
        request_effort = (model.get("extra_body") or {}).get("reasoning_effort")
        if template_effort is not None and request_effort is not None:
            raise ValueError("Set the policy reasoning effort in chat_template_kwargs or in extra_body, not in both")
        reasoning_effort = request_effort if template_effort is None else template_effort
    if reasoning_effort is not None and reasoning_effort not in REASONING_EFFORTS:
        raise ValueError(f"Policy reasoning effort must be null or one of {', '.join(REASONING_EFFORTS)}")
    output_permissions = resource.get("output_permissions", "private")
    if output_permissions not in ("private", "umask", "reports_umask"):
        raise ValueError("output_permissions must be private, umask or reports_umask")
    output_token_limit = resource.get("policy_output_token_limit")
    if output_token_limit is not None:
        if raw_receipt:
            raise ValueError("policy_output_token_limit requires the vllm_model profile")
        if type(output_token_limit) is not int or output_token_limit < 1:
            raise ValueError("policy_output_token_limit must be null or a positive integer")
    phases = schedule(output_token_limit)
    profile = f"adaptive_first_complete_{reasoning_effort}_effort" if reasoning_effort else "adaptive_first_complete"
    if phases != PHASES:
        # A limit below a scheduled cap changes the schedule, so the profile's name carries it.
        profile += f"_output_limit_{output_token_limit}"
    dataset = Dataset(resource["dataset_dir"], synthetic=resource["synthetic"])
    if not dataset.synthetic:
        source_preflight(resource["split_registry_path"], resource["ground_truth_path"], directory=dataset.directory)
    directory = private_path(Path(resource["receipt_dir"]))
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Result files stay private unless the operator lets the process umask decide who reads them: all of them, or
    # with reports_umask only the summary and aggregate metrics, which carry no rollout or input text.
    shared = output_permissions != "private"
    report_mode = umask_read_mode() if shared else 0o600
    output_mode = report_mode if output_permissions == "umask" else 0o600
    if raw_receipt:
        policy = {
            **{k: model[k] for k in ["endpoint", "model", "api_key_env"]},
            "reasoning_effort": reasoning_effort,
        }
    else:
        # Gym's own listen address can change when servers restart; it is not a generation setting.
        policy_config = OmegaConf.create({key: value for key, value in model.items() if key not in {"host", "port"}})
        recursively_hide_secrets(policy_config)
        policy = {"model_type": model_type, "config": OmegaConf.to_container(policy_config, resolve=True)}
    settings = {
        "policy": policy,
        "judge": {
            k: resource[k]
            for k in [
                "judge_endpoint",
                "judge_model",
                "judge_api_key_env",
                "judge_reasoning",
            ]
        },
        "policy_assets": dataset.pin["policy_assets"],
        "profile": profile + "_v1",
        "response_source": resource.get("response_source", "raw_receipt"),
        "runtime": runtime_identity(),
        "observability": {
            "enabled": global_config_dict.get("observability_enabled", False),
            "capture_dir": global_config_dict.get("model_call_capture_dir"),
        },
    }
    if resource.get("judge_evidence_transport", "quotes") != "quotes":
        settings["judge"]["judge_evidence_transport"] = resource["judge_evidence_transport"]
    if output_token_limit is not None:
        # Recorded only when set, so a run without a limit keeps the settings it had before the limit existed.
        settings["policy_output_token_limit"] = output_token_limit
    settings = OmegaConf.to_container(OmegaConf.create(settings), resolve=True)
    helper = RolloutCollectionHelper()
    capture_dirs = model_call_capture_dirs_from_config(global_config_dict)
    output = private_path(Path(config.output_jsonl_fpath))
    for capture_dir in map(private_path, capture_dirs):
        if output_permissions == "reports_umask" and output.is_relative_to(capture_dir):
            raise ValueError(
                "reports_umask needs the output outside the model-call capture directory, which is private"
            )
        if output_permissions != "umask":
            # Capture files follow the umask and hold the requests and answers, so their directory must be private.
            capture_dir.mkdir(parents=True, exist_ok=True)
            capture_dir.chmod(0o700)
    client = helper.setup_server_client()
    raw_rows = list((await asyncio.to_thread(indexed, Path(config.input_jsonl_fpath), "task_id")).values())
    canonical_rows = [
        {k: row[k] for k in ["task_id", "verifier_metadata", "responses_create_params"]} for row in raw_rows
    ]
    if canonical_rows != dataset.prepared():
        raise ValueError("Prepared input differs from frozen dataset")
    if output_permissions == "reports_umask":
        # The shared aggregate carries every numeric field of a record, so no other input field may enter one.
        # Dataset collation adds the routing field.
        for row, canonical in zip(raw_rows, canonical_rows, strict=True):
            if row != canonical and row != {**canonical, TASK_SOURCE_KEY_NAME: "agentic_if_realworld_resources"}:
                raise ValueError(
                    "reports_umask needs prepared rows with only task_id, verifier_metadata, responses_create_params "
                    f"and an optional {TASK_SOURCE_KEY_NAME} of agentic_if_realworld_resources"
                )
    selected_rows = raw_rows[: config.limit] if config.limit else raw_rows
    rows = helper.preprocess_examples(
        selected_rows,
        agent_map={"_default": "agentic_if_realworld_agent"},
        global_config_dict=global_config_dict,
    )
    by_id = {r["task_id"]: r for r in rows}
    published_before = output.exists()
    if published_before and not config.resume_from_cache:
        raise ValueError("Existing rollout output requires explicit resume or a new run directory")
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o755 if shared else 0o700)
    lock = (directory / ".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if config.resume_from_cache and output.exists():
            for identifier in indexed(output, "task_id"):
                if identifier not in by_id or not (directory / "cells" / (judge.sha(identifier) + ".json")).exists():
                    raise ValueError("Missing journal for published rollout; reconcile this run before resuming")
        snapshot = OmegaConf.create(global_config_dict)
        OmegaConf.resolve(snapshot)
        recursively_hide_secrets(snapshot)
        snapshot_path = private_path(output.parent / "resolved-config.yaml")
        if snapshot_path.exists():
            if not config.resume_from_cache:
                raise ValueError("Existing resolved config requires resume or a new run directory")
        inventory = private_path(materialized_path_for(output))
        inventory_text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
        if inventory.exists():
            if not config.resume_from_cache or inventory.read_text(encoding="utf-8") != inventory_text:
                raise ValueError("Materialized rollout inventory mismatch")
        else:
            if config.resume_from_cache and (output.exists() or (directory / "cells").exists()):
                raise ValueError("Missing materialized rollout inventory; preserve this run and start a new directory")
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=inventory.parent, delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    stream.write(inventory_text)
                    stream.flush()
                    os.fsync(stream.fileno())
                    temporary.replace(inventory)
                finally:
                    temporary.unlink(missing_ok=True)
        if not snapshot_path.exists():
            # JSON is valid YAML; reuse the atomic private receipt writer.
            write(snapshot_path, OmegaConf.to_container(snapshot, resolve=True))
        # A resume keeps both files' bytes; their permissions follow this run's setting like the other result files.
        inventory.chmod(output_mode)
        snapshot_path.chmod(output_mode)
        # failures halt admission; deferred (receipted transport) failures wait for a resume while other tasks run.
        results, failures, deferred, validated_results = [], [], [], {}
        # Tasks that lost an attempt to the endpoint's HTTP error in this process, not in a run this one resumes.
        lost_now = set()
        writing_failed = False
        # Each task keeps its own journal and receipts, so tasks run concurrently (sequential by default).
        slots = asyncio.Semaphore(config.num_samples_in_parallel or 1)
        writing = asyncio.Lock()

        async def collect(row: dict, *, validate_only: bool = False) -> dict | None:
            nonlocal writing_failed
            identifier = row["task_id"]

            async def generate(prepared, seed, cap, receipt_id, attempt_index):
                attempt = copy.deepcopy(by_id[prepared["task_id"]])
                attempt[ATTEMPT_INDEX_KEY_NAME] = attempt_index
                attempt["responses_create_params"].update(
                    max_output_tokens=cap,
                    metadata={"seed": str(seed), "receipt_id": receipt_id},
                )
                path = directory / "model" / (receipt_id + ".json")
                if not raw_receipt:
                    attempt["responses_create_params"]["metadata"]["extra_body"] = json.dumps({"seed": seed})
                    if path.exists():
                        raise ValueError("Existing model receipt requires reconciliation")
                    request = {
                        **dataset.request(prepared["task_id"]),
                        "seed": seed,
                        "max_tokens": cap,
                        "temperature": 0.7,
                    }
                    receipt = {
                        "status": "started",
                        "response_format": "gym_responses_v1",
                        "request_source": "frozen_logical_request",
                        "request_body": request,
                        "request_sha256": judge.sha(request),
                        "responses_create_params": copy.deepcopy(attempt["responses_create_params"]),
                        "raw_attempts": [],
                    }
                    write(path, receipt)
                completions = helper.run_examples([attempt], route_failures_to_sidecar=True, retry_requests=False)
                try:
                    request_row, agent_result = await next(iter(completions))
                    rollout = {**request_row, **agent_result}
                finally:
                    await completions.aclose()
                if not raw_receipt:
                    from nemo_gym.core import NeMoGymResponse

                    if "response" in rollout:
                        response = NeMoGymResponse.model_validate(rollout["response"])
                        response_path = path.with_suffix(".response.json")
                        write(response_path, rollout["response"])
                        receipt.update(
                            status="generated",
                            dispatch_status="response_received",
                            terminal=bool(response.error)
                            or (response.metadata or {}).get("nemo_gym_context_window_exceeded") == "true",
                            response=gym_response_completion(response),
                            raw_attempts=[{"path": str(response_path), "sha256": digest(response_path)}],
                        )
                    elif (http_status := policy_error_status(rollout, receipt_id)) is not None:
                        # The endpoint took this call and failed it: the attempt is used and nothing is sent again.
                        receipt.update(status="delivery_error", http_status=http_status, reason=f"HTTP_{http_status}")
                    else:
                        receipt.update(
                            status="delivery_error", dispatch_status="unknown", reason="missing_gym_response"
                        )
                    write(path, receipt)
                if not path.exists():
                    # Failed /run may have dispatched upstream: never automatically regenerate.
                    raise ValueError("Missing model receipt; reconcile ambiguous agent dispatch")
                receipt = read(path)
                if receipt["status"] == "started":
                    raise ValueError("Ambiguous upstream dispatch")
                if endpoint_error(receipt):
                    lost_now.add(prepared["task_id"])
                    LOGGER.warning(
                        "Task %s lost attempt %d of %d to the policy endpoint's error %s",
                        prepared["task_id"],
                        attempt_index + 1,
                        len(phases),
                        receipt["reason"],
                    )
                try:
                    canonical = delivered(receipt["response"])
                    complete = True
                except (ValueError, TypeError, KeyError):
                    canonical, complete = None, False
                if (
                    complete
                    and raw_receipt
                    and (
                        "response" not in rollout
                        or (rollout["response"].get("metadata") or {}).get("receipt_id") != receipt_id
                    )
                ):
                    raise ValueError("Complete delivery missing trusted Gym projection; reconcile receipt")
                return {
                    "complete": complete,
                    "model_responded": model_responded(receipt, rollout),
                    "terminal": receipt.get("terminal", False),
                    "dispatch_status": receipt.get("dispatch_status"),
                    "reason": receipt.get("reason"),
                    "canonical_response": canonical,
                    "rollout": rollout,
                    "receipt_path": str(path),
                    "receipt_sha256": digest(path),
                }

            async def verify(selected, criteria, identifier=identifier, *, cached_only=False, validate_only=False):
                path = Path(selected["receipt_path"])
                if digest(path) != selected["receipt_sha256"]:
                    raise ValueError("Saved delivery receipt changed")
                body = {
                    **by_id[identifier],
                    ATTEMPT_INDEX_KEY_NAME: selected["rollout"][ATTEMPT_INDEX_KEY_NAME],
                    "responses_create_params": selected["rollout"]["responses_create_params"],
                    "response": selected["rollout"]["response"],
                }
                if cached_only:
                    body["cached_judge_only"] = True
                if validate_only:
                    body["validate_judge_cache"] = True
                response = await client.post(
                    server_name="agentic_if_realworld_resources",
                    url_path="/verify",
                    json=body,
                    # Cache validation cannot dispatch a judge request, so a dropped connection is safe to retry.
                    _max_num_tries=3 if cached_only or validate_only else 1,
                    _retry_other_errors=False,
                )
                try:
                    try:
                        await raise_for_status(response)
                    except ClientResponseError as error:
                        if error.status in (401, 403):
                            raise judge_provider_stopped(
                                f"Judge credentials rejected (HTTP {error.status}) for {identifier}",
                                failure_kind=PROVIDER_CREDENTIALS_REJECTED,
                                operation="/verify",
                            ) from error
                        if error.status != 503 or cached_only or validate_only:
                            raise
                        detail = (getattr(error, "response_content", None) or b"").decode(errors="replace")[:1000]
                        raise DeferredJudgeError(f"/verify returned 503 for {identifier}: {detail}") from error
                    result = await get_response_json(response)
                    result.pop("cached_judge_only", None)
                    result.pop("validate_judge_cache", None)
                    return result
                finally:
                    response.release()

            if validate_only:
                return await run_cell(
                    dataset,
                    identifier,
                    directory=directory,
                    settings=settings,
                    generate=generate,
                    verify=verify,
                    resume=True,
                    validate_only=True,
                    phases=phases,
                )
            async with slots:
                # After a failure, admit no new task, but let started ones settle their journals.
                if failures:
                    return
                try:
                    result = validated_results.get(identifier)
                    if result is None:
                        result = await run_cell(
                            dataset,
                            identifier,
                            directory=directory,
                            settings=settings,
                            generate=generate,
                            verify=verify,
                            resume=config.resume_from_cache,
                            phases=phases,
                        )
                    # Exactly one canonical row per task; attempt placeholders never enter metrics.
                    state = read(directory / "cells" / (judge.sha(identifier) + ".json"))
                    landed = state.get("selected", state["attempts"][-1]).get("rollout", {})
                    record = {**row, **landed, **result}
                    # The agent skips inline judging; the driver verifies each selected delivery.
                    record["verification_skipped"] = "selected" not in state
                    lost = sum(endpoint_error(attempt) for attempt in state["attempts"])
                    record["endpoint_error_attempts"] = lost
                    if capture_dirs:
                        rollout_id = maybe_rollout_id_from_run_body(record)
                        if rollout_id:
                            await await_model_call_capture_quiescence(rollout_id, capture_dirs)
                        # Off the event loop: the merge waits on the claims file's lock.
                        await asyncio.to_thread(
                            merge_model_call_capture_into_record, record, capture_dirs, include_payloads=True
                        )
                        _attach_trajectory_record(record, record)
                    async with writing:
                        try:
                            results.append(record)
                            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                            stream.flush()
                            write_reports(staged_output, results, dataset)
                        except Exception:
                            writing_failed = True
                            raise
                    if identifier in lost_now and lost == len(phases):
                        # The endpoint is down, not the model: every task started now would lose its attempts too.
                        raise PolicyEndpointOutage(
                            f"The policy endpoint failed every attempt of {identifier} with an HTTP error;"
                            " no further task is started. Resume this run once the endpoint serves again."
                        )
                except DeferredJudgeError as error:
                    LOGGER.error("Task %s deferred to a resume: %r", identifier, error)
                    deferred.append(error)
                except (Exception, asyncio.CancelledError) as error:
                    LOGGER.error("Task %s failed: %r", identifier, error)
                    failures.append(error)

        if config.resume_from_cache:
            # Reject any saved task before dispatching new work or replacing published artifacts.
            for row in rows:
                validated_results[row["task_id"]] = await collect(row, validate_only=True)
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.stem}-") as pending:
            staged_output = Path(pending) / output.name
            stream = os.fdopen(os.open(staged_output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w")
            completed = False
            try:
                await asyncio.gather(*(collect(row) for row in rows))
                if failures or deferred:
                    raise (failures or deferred)[0]
                write_reports(staged_output, results, dataset)
                write(
                    staged_output.with_suffix(".run.json"),
                    {
                        "created_at": datetime.now(UTC).isoformat(),
                        "dataset": dataset.report,
                        "settings": settings,
                        "settings_sha256": judge.sha(settings),
                        "new_protocol_not_historical_reproduction": True,
                    },
                )
                completed = True
            finally:
                # A resume that did not reach every task keeps the published rows it would drop; otherwise the
                # settled rows are published, so one deferred task never hides the rest of the run.
                keep_published = published_before and len(results) + len(deferred) < len(rows)
                publish = completed or not (writing_failed or keep_published)
                try:
                    if publish:
                        write_reports(staged_output, results, dataset)
                        await write_aggregate_metrics(staged_output, results, client)
                finally:
                    try:
                        stream.flush()
                        os.fsync(stream.fileno())
                    finally:
                        stream.close()
                if publish:
                    staged_output.chmod(output_mode)
                    staged_output.replace(output)
                    shareable = {summary_path(output).name, aggregate_metrics_path(output).name}
                    for report in Path(pending).glob("*.json"):
                        report.chmod(report_mode if report.name in shareable else output_mode)
                        report.replace(output.parent / report.name)
    finally:
        lock.close()


def policy_error_status(rollout: dict, receipt_id: str) -> int | None:
    """Return the HTTP status when the policy endpoint answered an attempt's model call with 408 or 5xx, else None.

    The Environment Server returns such a call as a failure that keeps the agent's failed response, which names the
    attempt's receipt. The failure's recorded cause must end at the model request, with the status the endpoint
    answered. A call that got no reply has no status there, and any other status does not say that the endpoint
    took the call and failed to serve it: both stay uncertain.
    """
    answer = rollout.get("_ng_failure_partial_response") or {}
    report = FailureReportRow.report(rollout)
    event = report.events.get(report.failure_id)
    while event is not None and event.cause_id is not None:  # A valid report has no cycle and no missing cause.
        event = report.events[event.cause_id]
    if (
        answer.get("status") != "failed"
        or (answer.get("metadata") or {}).get("receipt_id") != receipt_id
        or report.omitted
        or event is None
        or event.boundary != FailureBoundary.MODEL
        or event.operation != "model_request"
    ):
        return None
    status = event.http_status
    return status if status is not None and (status == 408 or status >= 500) else None


def model_responded(receipt: dict, rollout: dict) -> bool:
    """Return whether the model itself ended an attempt's generation, with a complete answer or not.

    True only for an ending the model owns: it stopped by itself (with text, with nothing or with a tool call the
    request never offered), at its output cap or for repetition. False for a provider or transport error, a request
    refused before generation (it has no output tokens, such as one beyond the context window), a generation the
    provider cancelled or filtered and any other ending: none is the model's failure.
    """
    response = rollout.get("response") or {}
    if (
        receipt["status"] != "generated"
        or receipt.get("terminal", False)
        or response.get("error")
        or ((response.get("usage") or {}).get("output_tokens") or 0) <= 0
    ):
        return False
    if receipt.get("response_format") == "gym_responses_v1":
        status = response.get("status")
        reason = (response.get("incomplete_details") or {}).get("reason")
        if status == "incomplete" and reason is None:
            # The agent marks a turn the model ended with reasoning only, or with nothing, this way.
            ended = (response.get("metadata") or {}).get("ng_termination_reason")
            return ended in {"incomplete_reasoning", "empty_output"}
        # A completed response that holds a tool call is the model's ending too: the agent does not run the call.
        return (status, reason) in {("completed", None), ("incomplete", "max_output_tokens")}
    # A raw receipt keeps the provider's own finish reason; "abort" is a generation the provider cancelled.
    # The tuple compares by equality, so a finish reason that is not a string is simply not the model's.
    choices = (receipt.get("response") or {}).get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        return False
    finish = choices[0].get("finish_reason")
    return finish in ("stop", "length", "repetition", "tool_calls", "function_call") and isinstance(
        choices[0].get("message"), dict
    )


def write_reports(output: Path, results: list[dict], dataset: Dataset) -> None:
    """Save full-denominator progress while task collection is still running."""
    write(summary_path(output), summarize(results, dataset))


def summary_path(output: Path) -> Path:
    return output.with_suffix(".summary.json")


def aggregate_metrics_path(output: Path) -> Path:
    return output.with_name(output.stem + "_aggregate_metrics.json")


async def write_aggregate_metrics(output: Path, records: list[dict], client: ServerClient) -> None:
    """Aggregate settled full records through the resource server and save Gym's artifact shape."""
    from nemo_gym.client import get_response_json, raise_for_status

    stripped = []
    for record in records:
        entry = {
            key: value
            for key, value in record.items()
            if key
            not in (
                "response",
                "responses_create_params",
                NG_AGENT_OBSERVATIONS_KEY,
                "ng_model_call_capture",
                NG_TRAJECTORY_KEY,
            )
        }
        response = record.get("response") or {}
        metadata = {
            key: response[key] for key in ("usage", "incomplete_details", "metrics") if response.get(key) is not None
        }
        if metadata:
            entry["response"] = metadata
        stripped.append(entry)
    response = await client.post(
        server_name="agentic_if_realworld_resources",
        url_path="/aggregate_metrics",
        json=AggregateMetricsRequest(verify_responses=stripped),
    )
    try:
        await raise_for_status(response)
        aggregate = AggregateMetrics.model_validate(await get_response_json(response))
    finally:
        response.release()
    write(
        aggregate_metrics_path(output),
        [
            {
                "agent_ref": {"name": "agentic_if_realworld_agent"},
                "_ng_environment_server": "agentic_if_realworld_environment",
                **aggregate.model_dump(exclude_none=True),
            }
        ],
    )


def umask_read_mode() -> int:
    """Return the read permissions the process umask leaves a new file; only its owner may write it."""
    umask = os.umask(0o077)  # Python reads the umask only by setting it; keep new files private meanwhile.
    os.umask(umask)
    return 0o644 & ~umask
