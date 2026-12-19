# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import hashlib
import io
import json
import tarfile
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from omegaconf import DictConfig, OmegaConf

from benchmarks.benchcad_v2_1 import agent_session, collection, opencode, prepare, release
from benchmarks.benchcad_v2_1.api_meter import meter_spec, validate_usage
from benchmarks.benchcad_v2_1.collection import aggregate
from benchmarks.benchcad_v2_1.opencode import agent_prompt, restore_workspace
from benchmarks.benchcad_v2_1.prepare import verify_inputs
from benchmarks.benchcad_v2_1.release import case_directory, example_pcb_score
from nemo_gym.rollouts.rollout_collection import RolloutCollectionConfig
from nemo_gym.sandbox.providers.base import SandboxExecResult, SandboxSpec


DIRECTORY = Path(__file__).resolve().parents[3] / "benchmarks/benchcad_v2_1"
TAG_REVISION = "b3e96f65c015d5d83e5163eaf0bfa15197a6db2b"


def record(case, value, *, split="examples", pending=False):
    return {"task_id": case, "reward": value, "verifier_metadata": {"split": split}, "mask_sample": pending}


def test_average_cases_before_repeats_and_require_settled_core():
    rows = [record("task1/case1", 0), record("task1/case1", 1), record("task2/case1", 1)]
    expected = {"task1/case1": 2, "task2/case1": 1}
    score = aggregate(rows, expected=expected)
    assert score["mean/reward"] == 0.75
    assert "benchcad/core_mean" not in score
    rows.append(record("task3/case1", 0, pending=True))
    partial = aggregate(rows, expected=expected | {"task3/case1": 1})
    assert partial["benchcad/provisional_mean"] == 0.75
    assert partial["trials/settled"] == 3 and "mean/reward" not in partial
    rows = [record(f"task1/case{i}", int(i > 0), split="core") for i in range(100)]
    assert aggregate(rows, expected={row["task_id"]: 1 for row in rows})["benchcad/core_mean"] == 0.99


def test_provisional_mean_excludes_cases_with_pending_or_missing_repeats() -> None:
    expected = {"task1/case1": 2, "task2/case1": 1}
    rows = [record("task1/case1", 1), record("task2/case1", 0)]
    for missing in ([], [record("task1/case1", 0, pending=True)]):
        partial = aggregate(rows + missing, expected=expected)
        assert partial["benchcad/provisional_mean"] == 0
        assert partial["cases/settled"] == 1 and partial["trials/settled"] == 2
        assert "mean/reward" not in partial
    completed = aggregate(rows + [record("task1/case1", 1)], expected=expected)
    assert completed["mean/reward"] == 0.5


def test_prepared_case_remains_identical_to_the_release(tmp_path):
    files = {
        "dataset.json": b"{}",
        "task1/TASK.md": b"instruction",
        "task1/eval.toml": b"",
        "task1/cases/case1/input/drawing.txt": b"part",
    }
    for name, data in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (tmp_path / "MANIFEST.sha256").write_text(
        "".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in files.items())
    )
    verify_inputs(tmp_path, ["task1/case1"])
    (tmp_path / "task1/TASK.md").write_text("different")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_inputs(tmp_path, ["task1/case1"])


def test_example_selection_exposes_only_task_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prepare, "check_checkout", lambda path: path)
    for task in range(1, 7):
        for case in range(1, 3 if task <= 3 else 2):
            folder = case_directory(tmp_path / "examples", f"task{task}/case{case}")
            folder.mkdir(parents=True)
            (folder / "case.json").write_text('{"private": "ground truth"}')
    args = dict(checkout=str(tmp_path), split="examples", output=str(tmp_path / "tasks.jsonl"))
    output = prepare.prepare(cases=["task6/case1"], **args)
    assert json.loads(output.read_text()) == {
        "task_id": "task6/case1",
        "responses_create_params": {"input": []},
        "verifier_metadata": {"case": "task6/case1", "split": "examples"},
    }
    for selection in ([], ["task6/case1", "task6/case1"], ["task6/case2"]):
        with pytest.raises(ValueError, match="Invalid or duplicate"):
            prepare.prepare(cases=selection, **args)


def test_workspace_rejects_links_outside_the_trial(tmp_path: Path) -> None:
    archive = tmp_path / "work.tar"
    with tarfile.open(archive, "w") as stream:
        link = tarfile.TarInfo("answer.py")
        link.type = tarfile.SYMTYPE
        link.linkname = "../private"
        stream.addfile(link)
    with pytest.raises(tarfile.LinkOutsideDestinationError):
        restore_workspace(archive, tmp_path / "submission")


def test_workspace_restores_regular_files(tmp_path):
    archive = tmp_path / "work.tar"
    with tarfile.open(archive, "w") as stream:
        info = tarfile.TarInfo("answer.py")
        data = b"print(1)"
        info.size = len(data)
        stream.addfile(info, io.BytesIO(data))
    dest = tmp_path / "out"
    restore_workspace(archive, dest)
    assert (dest / "answer.py").read_bytes() == data


def test_invalid_case_id_is_rejected():
    with pytest.raises(ValueError, match="Invalid BenchCAD case ID"):
        case_directory(Path("."), "examples/task1/case1")


def test_pcb_example_diagnostic_never_changes_released_split_grade():
    args = dict(
        status="pending",
        reason="T6 not in position mode (legacy)",
        scorer={"status": "ok", "score": 0.75, "correspondence_mode": "legacy"},
    )
    assert example_pcb_score(split="examples", **args) == 0.75
    assert example_pcb_score(split="public", **args) is None
    assert example_pcb_score(split="core", **args) is None


def test_opencode_preserves_task_and_submission_instructions() -> None:
    task = "Model the pictured part.\n\nWrite the result to /work/answer.py and call tools.finish."
    instruction = (
        "CAD workspace, over at most 500,000 output tokens.\n\n"
        f"{task}\n\nThe budget counts every model call. Check the token meter. "
        "The run also stops after 8 hours of wall-clock time."
    )
    assert (
        agent_prompt(instruction) == f"CAD workspace.\n\n{task}\n\nThe run stops after 8 hours of wall-clock time.\n"
    )
    assert agent_prompt(instruction, use_api_meter=True) == instruction
    with pytest.raises(ValueError, match="instruction format"):
        agent_prompt("Unexpected release format.\n\n" + task)


def test_core_uses_only_the_opencode_agent() -> None:
    cfg = OmegaConf.load(DIRECTORY / "config.yaml")
    manifest = OmegaConf.load(DIRECTORY / "manifest.yaml")
    assert manifest.agent_server == "opencode_agent"
    assert [k for k in cfg if isinstance(cfg[k], DictConfig) and "responses_api_agents" in cfg[k]] == [
        "opencode_agent"
    ]
    agent = cfg.opencode_agent.responses_api_agents.opencode_agent
    (dataset,) = agent.datasets
    (declared,) = manifest.datasets
    assert dict(dataset) == {**declared, "taskset": manifest.name}
    assert dataset.jsonl_fpath == "benchmarks/benchcad_v2_1/data/core.jsonl"
    assert dataset.prepare_script == "benchmarks/benchcad_v2_1/prepare.py"
    assert dataset.num_repeats == 1
    assert agent.output_token_policy == "fixed" and agent.max_output_tokens == 32_768
    assert agent.context_window == 512_000 and agent.timeout == 8 * 3600
    assert agent.opencode_config.permission.task == "deny"


def test_api_meter_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BENCHCAD_USE_API_METER", raising=False)
    cfg = OmegaConf.load(DIRECTORY / "config.yaml")
    agent = cfg.opencode_agent.responses_api_agents.opencode_agent
    assert cfg.benchcad.use_api_meter is False and agent.plugins == []
    monkeypatch.setenv("BENCHCAD_USE_API_METER", "true")
    assert cfg.benchcad.use_api_meter is True and agent.plugins == ["/opt/benchcad/meter.mjs"]
    cfg.benchcad.use_api_meter = False
    assert agent.plugins == []


def test_api_meter_forwards_to_the_specific_rollout() -> None:
    spec = meter_spec(SandboxSpec(image="python"), model_url="http://model:8000/ng-rollout/11-0/v1/", budget=500_000)
    assert spec.env["METER_UPSTREAM_OPENAI"] == "http://model:8000/ng-rollout/11-0"
    assert spec.env["METER_BUDGET"] == "500000"


def test_final_model_call_can_cross_budget_and_the_existing_submission_is_eligible(tmp_path: Path) -> None:
    usage = {
        "budget": 500_000,
        "generation_requests": 2,
        "budget_hit": True,
        "over_budget": 100,
        "usage_unread": 0,
        "output_tokens": 500_100,
        "in_flight": 0,
        "max_in_flight": 1,
        "refused": 1,
    }
    requests = [
        {"status": 200, "usage_read": True, "output_tokens": 499_900},
        {"status": 200, "usage_read": True, "output_tokens": 200},
        {"status": 400, "refused": True},
    ]
    (tmp_path / "usage.json").write_text(json.dumps(usage))
    (tmp_path / "requests.jsonl").write_text("".join(json.dumps(row) + "\n" for row in requests))
    summary = validate_usage(tmp_path, budget=500_000, agent_ok=False)
    assert summary["output_tokens"] == 500_100 and summary["over_budget"] == 100
    assert summary["refused"] == 1 and summary["budget_hit"]

    for changed in ({"usage_unread": 1}, {"in_flight": 1}, {"output_tokens": 5}, {"budget": 10}):
        (tmp_path / "usage.json").write_text(json.dumps(usage | changed))
        with pytest.raises(RuntimeError, match="Incomplete"):
            validate_usage(tmp_path, budget=500_000, agent_ok=True)
    (tmp_path / "usage.json").write_text(json.dumps(usage | {"refused": 0}))
    with pytest.raises(RuntimeError, match="Incomplete"):
        validate_usage(tmp_path, budget=500_000, agent_ok=False)
    (tmp_path / "requests.jsonl").write_text("".join(json.dumps(row) + "\n" for row in requests[:2]))
    with pytest.raises(RuntimeError, match="without a confirmed budget refusal"):
        validate_usage(tmp_path, budget=500_000, agent_ok=False)
    assert validate_usage(tmp_path, budget=500_000, agent_ok=True)["refused"] == 0


def test_customized_needs_publishers_large_record_fix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(release.subprocess, "check_output", lambda *args, **kwargs: "")
    monkeypatch.setattr(release, "checkout_revision", lambda path: TAG_REVISION)
    with pytest.raises(ValueError, match=release.REVISION):
        release.check_checkout(tmp_path)
    monkeypatch.setattr(release, "checkout_revision", lambda path: release.REVISION)
    assert release.check_checkout(tmp_path) == tmp_path


@pytest.fixture
def collection_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[RolloutCollectionConfig, DictConfig]:
    case = "task1/case1"
    source = tmp_path / "input.jsonl"
    out = tmp_path / "rollouts.jsonl"
    provider = tmp_path / "provider.yaml"
    provider.write_text("sandbox: {}")
    row = {
        "task_id": case,
        "responses_create_params": {"input": []},
        "verifier_metadata": {"case": case, "split": "public"},
    }
    source.write_text(json.dumps(row) + "\n")
    args = RolloutCollectionConfig(input_jsonl_fpath=str(source), output_jsonl_fpath=str(out), resume_from_cache=True)
    cfg = OmegaConf.load(DIRECTORY / "config.yaml")
    cfg.benchcad.update(
        {"checkout": str(tmp_path), "sandbox_config": str(provider), "data": None, "use_api_meter": True}
    )
    cfg.policy_model_name = "model"
    cfg.temperature = 0.6
    cfg.policy_model.responses_api_models.vllm_model.sampling_overrides = {"temperature": "${temperature}"}
    monkeypatch.setattr(collection, "check_checkout", lambda checkout: checkout)
    monkeypatch.setattr(collection, "get_server_url", lambda name: "http://gateway")
    return args, cfg


@pytest.mark.asyncio
@pytest.mark.parametrize("meter", [False, True])
async def test_collect_selected_case_five_times(
    collection_setup, monkeypatch: pytest.MonkeyPatch, meter: bool
) -> None:
    args, cfg = collection_setup
    cfg.benchcad.use_api_meter = meter
    source = Path(args.input_jsonl_fpath)
    case = "task2/case3"
    source.write_text(source.read_text() + source.read_text().replace("task1/case1", case))
    args.task_ids = [case]
    args.num_repeats = 5

    async def run_opencode(*, rollout_id, use_api_meter, **kwargs):
        assert use_api_meter is meter
        assert kwargs["agent_url"] == "http://gateway/opencode_agent"
        return {"status": "scored", "score": float(not rollout_id.endswith("-0"))}

    monkeypatch.setattr(collection, "get_server_url", lambda name: f"http://gateway/{name}")
    monkeypatch.setattr(opencode, "run", run_opencode)
    await collection.collect(args, cfg)
    out = Path(args.output_jsonl_fpath)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(row["task_id"], row["_ng_rollout_index"]) for row in rows] == [(case, i) for i in range(5)]
    assert len({row["artifacts"] for row in rows}) == 5
    metrics = json.loads(out.with_name("rollouts_aggregate_metrics.json").read_text())[0]
    assert metrics["agent_ref"] == {"name": "opencode_agent"}
    assert metrics["key_metrics"] == {"mean/reward": 0.8}
    cfg.benchcad.use_api_meter = not meter
    with pytest.raises(ValueError, match="matching resume"):
        await collection.collect(args, cfg)


@pytest.mark.asyncio
async def test_opencode_pending_requires_explicit_resume_with_same_settings(
    collection_setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    args, cfg = collection_setup
    source, out = Path(args.input_jsonl_fpath), Path(args.output_jsonl_fpath)
    row = json.loads(source.read_text())
    case = row["task_id"]
    attempts = []

    async def run(**kwargs):
        attempts.append(kwargs["case"])
        if len(attempts) == 1:
            raise RuntimeError("missing verifier record")
        return {"score": 0, "status": "no_submission"}

    monkeypatch.setattr(collection.opencode, "run", run)
    with pytest.raises(RuntimeError, match="unsettled"):
        await collection.collect(args, cfg)
    assert attempts == [case] and json.loads(out.read_text())["mask_sample"]
    row["verifier_metadata"]["split"] = "core"
    source.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="matching resume"):
        await collection.collect(args, cfg)
    row["verifier_metadata"]["split"] = "public"
    source.write_text(json.dumps(row) + "\n")
    cfg.temperature = 0.8
    with pytest.raises(ValueError, match="matching resume"):
        await collection.collect(args, cfg)
    cfg.temperature = 0.6
    await collection.collect(args, cfg)
    await collection.collect(args, cfg)
    assert attempts == [case, case]
    assert not json.loads(out.read_text())["mask_sample"]
    assert json.loads(out.with_name("rollouts_aggregate_metrics.json").read_text())[0]["key_metrics"] == {
        "mean/reward": 0
    }


def test_verifier_requires_matching_pins_and_a_consistent_decision() -> None:
    pins = {"case": "t1-case1", "harness_commit": release.REVISION}
    detail = {"status": "scored", "pins": pins}
    reward = {"reward": 0.625, "error": 0, "no_answer": 0}
    assert opencode._grade(reward, detail, pins=pins, split="public") == ("scored", 0.625)
    for wrong in ({"case": "t1-case2"}, {"harness_commit": TAG_REVISION}):
        with pytest.raises(ValueError, match="mismatched task pins"):
            opencode._grade(reward, detail, pins=pins | wrong, split="public")
    for inconsistent in ({"reward": float("nan")}, {"reward": 1.1}, {"no_answer": 1}):
        with pytest.raises(ValueError, match="Inconsistent"):
            opencode._grade(reward | inconsistent, detail, pins=pins, split="public")
    missing = {"reward": 0, "error": 0, "no_answer": 1}
    decision = opencode._grade(missing, detail | {"status": "no_submission"}, pins=pins, split="public")
    assert decision == ("no_submission", 0)
    with pytest.raises(RuntimeError, match="verifier unavailable"):
        opencode._grade(
            {"reward": 0, "error": 1, "no_answer": 0},
            {"status": "pending", "why": "verifier unavailable"},
            pins=pins,
            split="public",
        )


@pytest.fixture
def activation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    box = Mock()
    box.serialize = AsyncMock(return_value={"id": "sandbox"})
    box.exec = AsyncMock(return_value=SandboxExecResult("/tmp/cli.events.jsonl", "", 0))

    async def download(source, destination):
        if source.endswith("work.tar"):
            with tarfile.open(destination, "w") as archive:
                data = b"result = build_part()"
                info = tarfile.TarInfo("answer.py")
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        else:
            destination.write_text('{"type":"step_finish"}\n')

    box.download = AsyncMock(side_effect=download)
    calls = []
    replies = {"responses": {"status": "completed"}, "close": {}}

    async def request(method, url, *, json, cookies, **kwargs):
        calls.append((url, json, cookies.copy()))
        reply = replies.get(url.split("/")[-1], {})
        if isinstance(reply, Exception):
            raise reply
        response = AsyncMock()
        response.status = reply if isinstance(reply, int) else 200
        response.cookies = {"session": Mock(value="cookie")}
        response.json.return_value = reply
        response.text.return_value = "upstream error"
        return response

    monkeypatch.setattr(agent_session, "request", request)

    async def run():
        return await agent_session.run_agent(
            box=box,
            provider_name="sandbox",
            case="task1/case1",
            rollout_id="0-0",
            agent_url="http://agent",
            timeout_s=3600,
            prompt="Build the part.",
            effort=None,
            output=tmp_path,
            workspace_archive=tmp_path / "work.tar",
        )

    return run, box, calls, replies


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [200, 502])
async def test_activation_closes_its_session_even_on_error(tmp_path: Path, activation, status: int) -> None:
    run, box, calls, replies = activation
    if status == 502:
        replies["responses"] = 502
        with pytest.raises(RuntimeError, match="HTTP 502"):
            await run()
        box.download.assert_not_awaited()
    else:
        assert await run()
        assert (tmp_path / "opencode.jsonl").read_text() == '{"type":"step_finish"}\n'
        assert "trace_error" not in json.loads((tmp_path / "session.json").read_text())
        assert box.download.await_args_list[0].args[1] == tmp_path / "work.tar"
    create, activate, close = calls
    assert create[1]["sandbox_access"]["user"] == 65534
    assert activate[1]["input"] == [{"role": "user", "content": "Build the part."}]
    assert activate[1]["metadata"]["agent_timeout_sec"] == "3600"
    assert activate[2] == close[2] == {"session": "cookie"}
    assert close[0] == "http://agent/v1/agent_sessions/close"
    assert close[1]["agent_session_id"] == create[1]["agent_session_id"]
    assert close[1]["episode_id"] == create[1]["episode_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("lost_response", [True, False])
async def test_agent_deadline_recovers_answer_without_trace(tmp_path: Path, activation, lost_response: bool) -> None:
    run, box, _, replies = activation
    box.exec.return_value = SandboxExecResult("", "", 0)
    if lost_response:
        replies["responses"] = TimeoutError("no reply")
        replies["close"] = {
            "agent_observations": {"records": [{"kind": "sandbox", "role": "agent", "outcome": "timeout"}]}
        }
    else:
        replies["responses"] = {
            "status": "failed",
            "error": {"code": "server_error"},
            "metadata": {"ng_agent_outcome": json.dumps({"failure_kind": "agent_timeout"})},
        }
    assert await run()
    restore_workspace(tmp_path / "work.tar", tmp_path / "work")
    assert (tmp_path / "work/answer.py").read_text() == "result = build_part()"
    session = json.loads((tmp_path / "session.json").read_text())
    assert session["agent_timed_out"] and "found 0" in session["trace_error"]
    assert not (tmp_path / "opencode.jsonl").exists()


@pytest.mark.asyncio
async def test_trace_download_failure_keeps_workspace_and_records_gap(tmp_path: Path, activation) -> None:
    run, box, _, _ = activation
    download = box.download.side_effect

    async def fail_trace(source, destination):
        await download(source, destination)
        if source.endswith("events.jsonl"):
            raise OSError("incomplete download")

    box.download.side_effect = fail_trace
    assert await run()
    assert (tmp_path / "work.tar").is_file() and not (tmp_path / "opencode.jsonl").exists()
    session = json.loads((tmp_path / "session.json").read_text())
    assert "incomplete download" in session["trace_error"] and not session["agent_timed_out"]


@pytest.mark.asyncio
async def test_transport_timeout_is_not_an_agent_deadline(activation) -> None:
    run, box, calls, replies = activation
    replies["responses"] = TimeoutError("no reply")
    replies["close"] = {"agent_observations": {"records": [{"kind": "tool", "outcome": "timeout"}]}}
    with pytest.raises(TimeoutError, match="no reply"):
        await run()
    assert calls[-1][0].endswith("/close")
    box.download.assert_not_awaited()


@pytest.mark.asyncio
async def test_unconfirmed_cleanup_keeps_deadline_ungraded(activation) -> None:
    run, box, _, replies = activation
    replies["responses"] = {
        "status": "incomplete",
        "metadata": {"ng_agent_outcome": '{"failure_kind":"agent_timeout"}'},
    }
    replies["close"] = {"cleanup_confirmed": False}
    with pytest.raises(RuntimeError, match="confirm sandbox cleanup"):
        await run()
    box.download.assert_not_awaited()


@pytest.mark.asyncio
async def test_workspace_transfer_failure_is_fatal(activation) -> None:
    run, box, _, _ = activation
    box.download.side_effect = OSError("lost workspace")
    with pytest.raises(OSError, match="lost workspace"):
        await run()


@pytest.mark.asyncio
async def test_agent_never_receives_private_tests_or_supplies_its_own_grade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = "task1/case1"
    pins = {"case": "t1-case1", "agent_timeout_s": 28800, "score_timeout_s": 14400, "token_budget": 500000}
    config = tmp_path / "sandbox.yaml"
    config.write_text("sandbox: {opensandbox: {}}")
    monkeypatch.delenv("BENCHCAD_OPENCODE_PLUGIN_ARCHIVE", raising=False)
    monkeypatch.setattr(opencode, "check_checkout", lambda checkout: checkout)
    monkeypatch.setattr(opencode, "cases_in", lambda root, *, split: [case])

    def build(args, **kwargs):
        folder = args[-1] / pins["case"]
        inputs = folder / "environment/task"
        inputs.mkdir(parents=True)
        (inputs / "drawing").write_bytes(b"input")
        (folder / "tests").mkdir()
        (folder / "tests/pins.json").write_text(json.dumps(pins))
        (folder / "task.toml").write_text("[verifier.environment]\nmemory_mb = 8192")
        (folder / "instruction.md").write_text(
            "Workspace, over at most 500,000 tokens.\n\nWrite answer.py.\n\n"
            "The budget counts every model call. The run also stops after 8 hours."
        )

    async def activate(*, workspace_archive, **kwargs):
        # A file in /work with the same name as the verifier's result cannot decide the grade.
        fake = tmp_path / "reward.json"
        fake.write_text('{"reward":1,"error":0,"no_answer":0}')
        with tarfile.open(workspace_archive, "w") as archive:
            archive.add(fake, arcname="reward.json")
        return True

    async def download(path, dest):
        results = {
            "/logs/verifier/reward.json": {"reward": 0, "error": 0, "no_answer": 1},
            "/logs/verifier/detail.json": {"status": "no_submission", "pins": pins},
        }
        dest.write_text(json.dumps(results[path]))

    provider = Mock()
    provider.network_options.side_effect = lambda rule, hosts, options: {"rule": rule, "hosts": hosts}
    boxes = []

    def sandbox(provider, spec):
        box = AsyncMock()
        box.__aenter__.return_value = box
        box.exec.return_value = SandboxExecResult("", "", 0)
        box.download.side_effect = download
        if boxes:
            boxes[0][1].__aexit__.assert_awaited_once()
        boxes.append((spec, box))
        return box

    monkeypatch.setattr(opencode, "create_provider", lambda config: provider)
    monkeypatch.setattr(opencode, "AsyncSandbox", sandbox)
    monkeypatch.setattr(opencode.subprocess, "run", build)
    monkeypatch.setattr(opencode, "run_agent", activate)
    trial = await opencode.run(
        checkout=tmp_path,
        split="examples",
        data=None,
        case=case,
        model="model",
        effort=None,
        sandbox_config=config,
        image="cad",
        verifier_image="verifier",
        output=tmp_path / "run",
        agent_url="http://agent",
        model_url="http://gateway/v1",
    )
    (agent, _), (verifier, box) = boxes
    box.__aexit__.assert_awaited_once()
    assert agent.provider_options == {"rule": "hosts_only", "hosts": ["gateway"]}
    assert list(agent.files) == ["/tmp/inputs.tar"]
    with tarfile.open(fileobj=io.BytesIO(agent.files["/tmp/inputs.tar"])) as bundle:
        assert set(bundle.getnames()) == {".", "./drawing"}
    assert verifier.provider_options == {"rule": "no_network", "hosts": []}
    assert set(verifier.files) == {"/tmp/benchcad-tests.tar", "/tmp/benchcad-work.tar"}
    assert trial["status"] == "no_submission" and trial["score"] == 0 and not trial["reportable"]
    assert "token_budget" not in trial["pins"]
