# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collect one assistant turn with the stock vLLM model server and score the selected delivery."""

import asyncio
import fcntl
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import ClientConnectorError, ClientError, ConnectionTimeoutError

from nemo_gym.client import NeMoGymAsyncOpenAI, get_response_json
from nemo_gym.config import ATTEMPT_INDEX_KEY_NAME
from nemo_gym.rollouts import RolloutCollectionHelper, model_call_capture_dirs_from_config
from nemo_gym.utils import materialized_path_for
from resources_servers.non_agentic_if.delivery import (
    canonical_bytes,
    canonical_hash,
    policy_request,
    response_params,
    stored_capture,
)
from resources_servers.non_agentic_if.judge import (
    DIRECT_CODEX_PROFILE,
    INFERENCE_HUB_PROFILE,
    DeferredJudgeError,
    check_judge_access,
    check_judge_configuration,
)

from .prepare import (
    DEFAULT_DATA_DIR,
    ROOT,
    digest,
    fetch_release,
    prepared_rows,
    private_directory,
    records,
    write_private_bytes,
)


def _saved_result(path: Path, task_id: str, run_hash: str, captures: Path) -> dict:
    record = json.loads(path.read_bytes())
    saved = record.get("result") if isinstance(record, dict) else None
    result = saved.get("output") if isinstance(saved, dict) else None
    if (
        not isinstance(result, dict)
        or saved.get("run") != run_hash
        or result.get("task_id") != task_id
        or record.get("sha256") != canonical_hash(saved)
    ):
        raise ValueError("Saved rollout differs from its original result or run binding")
    for root, receipts in ((path.parent, saved["work_receipts"]), (captures, saved["captures"])):
        for name, expected in receipts.items():
            receipt = (root / name).resolve()
            if not receipt.is_relative_to(root.resolve()) or not receipt.is_file() or digest(receipt) != expected:
                raise ValueError("Saved rollout evidence differs from its original receipts")
    return result


async def _completion(helper: RolloutCollectionHelper, request: dict, directory: Path) -> dict:
    received = directory / "completion.json"
    recorded = directory / "request.json"
    not_sent = directory / "not-dispatched"
    try:
        directory.mkdir(mode=0o700)
    except FileExistsError:
        if not recorded.is_file() or json.loads(recorded.read_bytes()) != request:
            raise RuntimeError("Reconcile the saved policy request before resuming")
        if received.is_file():
            saved = json.loads(received.read_bytes())
            if saved.get("status") not in {"judge_deferred", "judge_interrupted"}:
                return saved
            # Resume verification only. Never regenerate a delivered policy answer.
            response = await helper.setup_server_client().request(
                server_name="non_agentic_if_resources",
                url_path="/verify",
                method="POST",
                json=request | {"response": saved["response"]},
                allow_redirects=False,
                _max_num_tries=1,
                _resend_after_disconnect=False,
            )
            async with response:
                response.raise_for_status()
                saved.update(await get_response_json(response))
            write_private_bytes(received, canonical_bytes(saved) + b"\n")
            return saved
        if not not_sent.exists():
            raise RuntimeError("Reconcile the ambiguous policy dispatch before resuming")
        not_sent.unlink()
    else:
        write_private_bytes(recorded, canonical_bytes(request) + b"\n")
    try:
        runs = helper.run_examples([request], retry_requests=False, scope_rollout_ids=False, enrich_results=True)
        try:
            _, completion = await next(iter(runs))
        finally:
            await runs.aclose()
    except (ClientConnectorError, ConnectionTimeoutError) as error:
        not_sent.touch()
        raise RuntimeError(
            "Policy server connection failed before dispatch. Resume the same run after recovery."
        ) from error
    except (ClientError, TimeoutError, ValueError) as error:
        raise RuntimeError("Reconcile the ambiguous policy dispatch before resuming") from error
    write_private_bytes(received, canonical_bytes(completion) + b"\n")
    return completion


async def _evaluate(
    row: dict,
    work: Path,
    captures: Path,
    *,
    helper: RolloutCollectionHelper,
    engine: NeMoGymAsyncOpenAI,
    model: str,
    context: int,
    manifest_hash: str,
    caps: list[int],
    rollout: dict,
    judge_profile: str = DIRECT_CODEX_PROFILE,
) -> dict:
    result_path = work / "result.json"
    if result_path.exists():
        return _saved_result(result_path, row["id"], manifest_hash, captures)
    work.mkdir(mode=0o700, exist_ok=True)
    output = {"task_id": row["id"], "reward": 0.0, "mask_sample": True, "status": "unscored_delivery"}
    work_receipts = []
    capture_receipts = {}
    base_request = policy_request(row, model)
    fields = ("model", "messages", "chat_template_kwargs")
    try:
        profile_path = work / "profile.json"
        if profile_path.exists():
            count = json.loads(profile_path.read_bytes())["count"]
        else:
            tokens = await engine.create_tokenize(**{key: base_request[key] for key in fields if key in base_request})
            count = tokens["count"]
            if type(count) is not int or count < 0:
                raise ValueError("Missing verified prompt token count")
            write_private_bytes(profile_path, canonical_bytes({"count": count}) + b"\n")
        work_receipts.append("profile.json")
        for attempt, cap in enumerate(dict.fromkeys(min(value, context - count) for value in caps)):
            if cap <= 0:
                break
            request = base_request | {"max_tokens": cap, "stream": False}
            episode = rollout | {ATTEMPT_INDEX_KEY_NAME: attempt, "responses_create_params": response_params(request)}
            result = await _completion(helper, episode, work / f"cap-{cap}")
            if "response" not in result or not result.get("status"):
                raise RuntimeError("Incomplete Gym episode. Inspect the saved turn before resuming.")
            output = episode | result
            _, _, capture = stored_capture(output["response"], captures)
            stream = output["response"]["metrics"]["upstream_chat_stream_sha256"]
            capture_receipts.update({f"{capture}.json": capture, f"{stream}.sse": stream})
            work_receipts.extend([f"cap-{cap}/request.json", f"cap-{cap}/completion.json"])
            if output["status"] == "retry_larger_cap":
                continue
            if output["status"] == "judge_deferred":
                raise DeferredJudgeError("Resume grading from the saved answer")
            if output["status"] in {"judge_interrupted", "interrupted_assessment"}:
                raise RuntimeError("Reconcile the interrupted judge dispatch before resuming")
            work_receipts.extend(
                name for name in ("selection.json", "delivery.json", "judge/result.json") if (work / name).is_file()
            )
            if output.get("judge_attempt") is not None:
                attempt_dir = f"judge/attempt-{output['judge_attempt']}"
                names = ["binding.json", "response.json"]
                names.extend(
                    ["http-status", "hub-response.json"]
                    if judge_profile == INFERENCE_HUB_PROFILE
                    else ["events.jsonl"]
                )
                work_receipts.extend(f"{attempt_dir}/{name}" for name in names)
            break
    except (ClientError, TimeoutError) as error:
        raise RuntimeError("Endpoint unavailable. Resume from the saved requests.") from error
    except (ValueError, KeyError) as error:
        raise RuntimeError("Check the saved episode and delivery evidence before resuming") from error
    if output["mask_sample"]:
        output["failure_kind"] = "non_agentic_if:" + output["status"]
    saved = {
        "output": output,
        "run": manifest_hash,
        "work_receipts": {name: digest(work / name) for name in work_receipts},
        "captures": capture_receipts,
    }
    write_private_bytes(result_path, canonical_bytes({"result": saved, "sha256": canonical_hash(saved)}) + b"\n")
    return output


async def run_rollout_collection(rollout_collection_config, global_config_dict) -> None:
    config = rollout_collection_config
    if config.upload_rollouts:
        raise ValueError("Non-Agentic IF requires upload_rollouts=false to keep rollouts private")
    if config.num_repeats != 1 or config.fan_out or config.responses_create_params:
        raise ValueError("Frozen evaluation requires one repeat without fan-out or request overrides")
    if config.task_ids is not None or config.task_ids_fpath is not None:
        raise ValueError("Select a bounded Non-Agentic IF run with --limit")
    if config.limit is not None and config.limit <= 0:
        raise ValueError("Non-Agentic IF requires a positive --limit")
    judge_profile = os.getenv("NON_AGENTIC_IF_JUDGE_PROFILE", DIRECT_CODEX_PROFILE)
    judge_settings = check_judge_configuration(judge_profile)
    policy = global_config_dict["policy_model"]["responses_api_models"]["vllm_model"]
    if (
        not policy.get("preserve_chat_message_layout")
        or not policy["upstream_chat_stream"]
        or not policy["return_token_id_information"]
    ):
        raise ValueError("Configure verified upstream Chat delivery and token capture")
    if policy.get("refit_output_budget_to_window") or policy.get("refit_output_budget_to_prompt"):
        raise ValueError("The model server must preserve the selected output cap")
    if policy.get("max_num_tries") != 1 or policy.get("max_http_attempts") != 1 or policy.get("sampling_overrides"):
        raise ValueError("Non-Agentic IF requires one policy attempt and frozen sampling controls")
    if not policy.get("preserve_reasoning_in_assistant_content") or not policy.get(
        "forward_request_chat_template_kwargs"
    ):
        raise ValueError("Preserve assistant history and request chat template settings")
    if policy.get("chat_template_kwargs") or policy.get("reasoning_effort_to_chat_template_kwargs"):
        raise ValueError("Non-Agentic IF requires frozen reasoning and chat template settings")
    if policy.get("extra_body"):
        raise ValueError("Non-Agentic IF requires the frozen policy request without Model Server extra_body overrides")
    endpoint = urlsplit(policy["base_url"])
    if (
        endpoint.scheme not in {"http", "https"}
        or not endpoint.hostname
        or any((endpoint.username, endpoint.password, endpoint.query, endpoint.fragment))
    ):
        raise ValueError("Configure a policy base URL without embedded credentials")
    captures = private_directory(Path(policy["upstream_chat_capture_dir"]))
    pin = json.loads((ROOT / "source_manifest.json").read_bytes())
    dataset = fetch_release(Path(os.environ.get("NON_AGENTIC_IF_DATA_DIR") or DEFAULT_DATA_DIR), pin)
    output_file = Path(config.output_jsonl_fpath)
    private_directory(output_file.parent, allow_private_ancestor=True)
    resources = global_config_dict["non_agentic_if_resources"]["resources_servers"]["non_agentic_if"]
    directory = private_directory(Path(resources["receipt_dir"]))
    if captures != Path(resources["capture_dir"]).resolve():
        raise ValueError("Verifier and model server must share the capture directory")
    capture_dirs = [
        private_directory(path, allow_private_ancestor=True)
        for path in model_call_capture_dirs_from_config(global_config_dict)
    ]
    with (directory / ".non-agentic-if.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output_file.exists() and not config.resume_from_cache:
            raise ValueError("Use a new private directory or resume the existing evaluation")
        expected = list(prepared_rows(dataset, pin))
        prepared = list(records(Path(config.input_jsonl_fpath)))
        if [{key: row[key] for key in expected[0]} for row in prepared] != expected:
            raise ValueError("Prepared rollout input differs from the frozen population")
        selected = prepared[: config.limit]
        helper = RolloutCollectionHelper()
        rows = helper.preprocess_examples(selected, agent_map={"_default": "non_agentic_if_agent"})
        by_id = {
            row["task_id"]: {
                **row,
                "_ng_environment_server": "non_agentic_if_environment",
                "selected_count": len(selected),
            }
            for row in rows
        }
        inventory = materialized_path_for(output_file)
        inventory_bytes = b"".join(canonical_bytes(row) + b"\n" for row in by_id.values())
        if inventory.exists():
            if not config.resume_from_cache or inventory.read_bytes() != inventory_bytes:
                raise ValueError("Materialized rollout inventory mismatch")
        elif (directory / "run-binding.json").exists() or output_file.exists():
            raise ValueError("Missing materialized rollout inventory. Reconcile this run before resuming.")
        else:
            write_private_bytes(inventory, inventory_bytes)
        requests = [row for row in records(dataset / "requests.jsonl") if row["id"] in by_id]
        engine = NeMoGymAsyncOpenAI(base_url=policy["base_url"], api_key=policy["api_key"], max_http_attempts=1)
        model = policy["model"]
        served = [row for row in (await engine.create_models())["data"] if row["id"] == model]
        if len(served) != 1 or type(served[0].get("max_model_len")) is not int or served[0]["max_model_len"] <= 0:
            raise ValueError("The served model must advertise its context length")
        manifest = json.loads((dataset / "release_manifest.json").read_bytes())
        binding = {
            "release": pin["artifacts"]["release_manifest.json"],
            "model": {key: served[0].get(key) for key in ("id", "root", "owned_by", "max_model_len")},
            "policy_base_url": policy["base_url"],
            "capture_dirs": [str(path) for path in capture_dirs],
            "requested_ids": sorted(by_id),
            "release_profile": manifest["profile"],
            "judge_profile": judge_settings,
            "model_runtime": {
                name: digest(ROOT.parents[1] / name)
                for name in (
                    "nemo_gym/client/openai_client.py",
                    "nemo_gym/models/model_call_capture.py",
                    "nemo_gym/models/chat_completions_converter.py",
                    "responses_api_models/vllm_model/app.py",
                    "responses_api_agents/simple_agent/app.py",
                    "environment_servers/single_agent_turn/app.py",
                    "environment_servers/single_agent_turn_legacy/app.py",
                    *(
                        f"resources_servers/non_agentic_if/{file}.py"
                        for file in ("app", "verifier", "judge", "delivery", "scoring", "reporting")
                    ),
                )
            },
            "runtime": {
                name: digest(ROOT / name)
                for name in (
                    "config.yaml",
                    "rollout_driver.py",
                )
            },
        }
        manifest_hash = canonical_hash(binding)
        identity = directory / "run-binding.json"
        if output_file.exists() and not identity.exists():
            raise ValueError("Missing binding for published rollouts")
        if identity.exists() and json.loads(identity.read_bytes()) != binding:
            raise ValueError("Existing run has a different model, dataset or sample binding")
        if identity.exists() and not config.resume_from_cache:
            raise ValueError("Use a fresh run directory or resume the existing evaluation")
        write_private_bytes(identity, canonical_bytes(binding) + b"\n")
        completed = {}
        for row in requests:
            result_path = directory / canonical_hash(row["id"]) / "result.json"
            if result_path.is_file():
                completed[row["id"]] = _saved_result(result_path, row["id"], manifest_hash, captures)
        if output_file.exists():
            published = set()
            for result in records(output_file):
                task = result["task_id"]
                if task in published or task not in completed or result != by_id[task] | completed[task]:
                    raise ValueError("Published rollout differs from its saved task evidence")
                published.add(task)
        if len(completed) < len(requests):
            await check_judge_access(judge_profile)
        slots = asyncio.Semaphore(config.num_samples_in_parallel or 1)

        failures = []
        deferred = []

        async def evaluate(row: dict) -> None:
            if row["id"] in completed:
                return
            async with slots:
                if failures:
                    return
                try:
                    completed[row["id"]] = await _evaluate(
                        row,
                        directory / canonical_hash(row["id"]),
                        captures,
                        helper=helper,
                        engine=engine,
                        model=model,
                        context=served[0]["max_model_len"],
                        manifest_hash=manifest_hash,
                        caps=manifest["profile"]["context_bounded_output_caps"],
                        rollout=by_id[row["id"]],
                        judge_profile=judge_profile,
                    )

                except DeferredJudgeError as error:
                    deferred.append(error)
                except Exception as error:
                    # Stop admissions, but let other in-flight requests finish their receipts.
                    failures.append(error)

        await asyncio.gather(*(evaluate(row) for row in requests))
        results = [by_id[task] | completed[task] for task in by_id if task in completed]
        write_private_bytes(output_file, b"".join(canonical_bytes(row) + b"\n" for row in results))
        if results and not config.disable_aggregation:
            await helper._call_aggregate_metrics(
                results, list(by_id.values()), output_file, export=not (failures or deferred)
            )
        if failures or deferred:
            raise (failures or deferred)[0]
