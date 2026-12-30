# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Episodes of the inspect environment server, run by real Inspect workers against a stub model endpoint."""

from pathlib import Path

import pytest

from environment_servers.inspect.tests.conftest import expected_reward, live_server, prepare, requires_worker, toy_ref
from nemo_gym.client import rollout_path_prefix


def _prompt(index: int) -> str:
    return f"Say the word output. ({index})"


@requires_worker
def test_one_worker_per_sample_scores_each_sample_and_sends_every_call_through_the_model_server(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 4})["rows"]
    assert [row["task_input"]["sample_id"] for row in rows] == ["q0", "q1", "q2", "q3"]

    with live_server(tmp_path) as live:
        replies = live.run_all(rows)
        workers_started = live.server._pool._count
    workers_left = list((tmp_path / "artifacts" / "workers").glob("w*"))

    assert [status for status, _ in replies] == [200] * 4
    for index, (_, reply) in enumerate(replies):
        result = reply["result"]
        assert result["reward"] == expected_reward(_prompt(index))
        assert result["reward_scorer"] == "includes"
        assert result["mask_sample"] is False
        assert result["inspect_samples"][0]["id"] == f"q{index}"
        assert result["inspect_run"]["inspect_ai"]
        assert result["inspect_run"]["samples_per_worker"] == 1
    # One request per sample reached the Model Server, filed under its episode and carrying its session header.
    calls = live.model_calls("policy_model")
    assert sorted(call["path"] for call in calls) == sorted(
        f"{rollout_path_prefix(f'r{index}')}/v1/chat/completions" for index in range(4)
    )
    assert all(call["headers"]["x-session-id"] in call["path"] for call in calls)
    assert sorted(request["session"] for request in live.stub.requests) == ["r0", "r1", "r2", "r3"]
    # Nothing was overridden, so the scores can be compared with published ones.
    assert all(reply["result"]["not_comparable_reasons"] == [] for _, reply in replies)
    # Four episodes at once got a worker each; shutdown stopped them and removed their private folders.
    assert 1 <= workers_started <= 4
    assert workers_left == []


@requires_worker
def test_batched_mode_runs_samples_together_in_one_worker_with_the_same_scores(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 6})["rows"]

    with live_server(tmp_path, samples_per_worker=4, max_workers=1) as live:
        replies = live.run_all(rows)
        workers_started = live.server._pool._count

    assert [status for status, _ in replies] == [200] * 6
    assert [reply["result"]["reward"] for _, reply in replies] == [expected_reward(_prompt(i)) for i in range(6)]
    assert all(reply["result"]["inspect_run"]["samples_per_worker"] == 4 for _, reply in replies)
    assert workers_started == 1
    # Every request still names its own episode, although the samples shared a process.
    by_session = {request["session"]: request["text"] for request in live.stub.requests}
    assert by_session == {f"r{index}": _prompt(index) for index in range(6)}


JUDGE = {"type": "responses_api_models", "name": "judge_model"}


def assert_not_admitted(status: int, reply: dict, code: str) -> None:
    """A row that arrives after a run stop: no worker, no model call, and a failure that costs it no attempt."""
    assert status == 200
    assert reply["result"] is None
    assert reply["failure"]["stage"] == "admission"
    assert reply["failure"]["terminal"] is False
    assert f"the run stopped ({code})" in reply["failure"]["failure_reason"]


@requires_worker
def test_a_role_judge_and_a_judge_looked_up_by_name_both_reach_the_judge_model_server(tmp_path: Path):
    role_rows = prepare(tmp_path, toy_ref("toy_role_judge"), task_args={"count": 2})["rows"]
    named_rows = prepare(tmp_path, toy_ref("toy_named_judge"), task_args={"count": 2})["rows"]

    with live_server(tmp_path, judge_model_server=JUDGE, model_roles={"grader": JUDGE}) as live:
        replies = live.run_all(role_rows + named_rows)

    assert [status for status, _ in replies] == [200] * 4
    # Four samples: four calls of the model under test and four judge calls, all through Gym, none anywhere else.
    assert len(live.model_calls("policy_model")) == 4
    judge_calls = live.model_calls("judge_model")
    assert len(judge_calls) == 4
    assert len(live.client.calls) == len(live.stub.requests) == 8
    # Each judge call is filed under the episode of the sample it grades.
    assert sorted(call["headers"]["x-session-id"] for call in judge_calls) == ["r0", "r1", "r2", "r3"]
    assert {call["body"]["model"] for call in judge_calls} == {"grader", "gpt-4o-mini"}
    for _, reply in replies:
        # A model role served by a Model Server of its own is not the eval's default.
        assert reply["result"]["not_comparable_reasons"] == [
            "model role 'grader' is served by Model Server 'judge_model'"
        ]
    for _, reply in replies[2:]:
        # The eval named its own judge: the result says so.
        assert any("names its own judge model" in notice for notice in reply["result"]["notices"])
        assert [call["model"] for call in reply["result"]["inspect_model_calls"]] == [
            "openai-api/gym/policy",
            "openai/gpt-4o-mini",
        ]


@requires_worker
def test_a_judge_call_with_no_model_server_stops_the_run(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy_named_judge"), task_args={"count": 2})["rows"]

    with live_server(tmp_path) as live:
        status, reply = live.run(rows[0])
        later_status, later_reply = live.run(rows[1], "r1")

    assert status == 503
    assert "model_not_routed" in reply["detail"]
    assert "judge_model_server" in reply["detail"]
    # The judge request never left Gym.
    assert [request["model"] for request in live.stub.requests] == ["policy"]
    # The run stays stopped: the next episode is not admitted, and no worker starts for it.
    assert_not_admitted(later_status, later_reply, "model_not_routed")
    assert live.server._pool._count == 1


@requires_worker
def test_a_model_on_a_provider_gym_does_not_route_stops_the_run(tmp_path: Path):
    # An Ollama model needs no package and no key, so Inspect would call its default local address directly.
    rows = prepare(tmp_path, toy_ref("toy_named_judge"), task_args={"count": 1, "judge": "ollama/llama3"})["rows"]

    with live_server(tmp_path, judge_model_server=JUDGE) as live:
        status, reply = live.run(rows[0])

    assert status == 503
    assert "ollama/llama3" in reply["detail"]
    assert "model_not_routed" in reply["detail"]
    assert [request["model"] for request in live.stub.requests] == ["policy"]


def test_a_model_request_that_names_no_running_episode_stops_the_run(tmp_path: Path):
    with live_server(tmp_path, worker_python=Path("/nonexistent/python")) as live:
        status, reply = live.post(
            "/model/w1/policy/v1/chat/completions",
            {"model": "policy", "messages": [{"role": "user", "content": "hi"}]},
            headers={"x-session-id": "none"},
        )
        row = {
            "task_id": {"taskset": "t", "task_id": "1"},
            "task_input": {"task": "inspect:inspect_evals/bbq", "sample_id": 1, "sample_hash": "0" * 64},
        }
        run_status, run_reply = live.run(row)
        later_status, later_reply = live.run(row, "later")

    assert status == 400
    assert "names no running episode" in reply["error"]["message"]
    assert live.client.calls == []
    # No episode was open to return the stop, so the first /run after it does, which ends the collector's run.
    assert run_status == 503
    assert "model_not_routed" in run_reply["detail"]
    assert_not_admitted(later_status, later_reply, "model_not_routed")


@requires_worker
def test_a_sample_that_differs_from_its_prepared_row_stops_the_run(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 2})["rows"]
    changed = {**rows[0], "task_input": {**rows[0]["task_input"], "sample_hash": "0" * 64}}

    with live_server(tmp_path) as live:
        status, reply = live.run(changed)
        later_status, later_reply = live.run(rows[1], "r1")

    assert status == 503
    assert "sample_hash_mismatch" in reply["detail"]
    assert "Prepare the task again" in reply["detail"]
    # The other way a sample can differ: an eval that builds its samples from randomness the load seed misses.
    assert "unseeded sample generation" in reply["detail"]
    assert live.stub.requests == []
    assert_not_admitted(later_status, later_reply, "sample_hash_mismatch")


@requires_worker
def test_sample_ids_that_are_patterns_select_only_themselves(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy_pattern_ids"))["rows"]
    ids = [row["task_input"]["sample_id"] for row in rows]
    assert ids == ["q*", "q[1]", "q1", "q?", "q2"]

    with live_server(tmp_path) as live:
        replies = live.run_all(rows)

    assert [status for status, _ in replies] == [200] * 5
    assert [reply["result"]["inspect_samples"][0]["id"] for _, reply in replies] == ids
    # `q*` as a pattern would have run all five samples: each id ran once, so five requests in all.
    assert sorted(request["text"] for request in live.stub.requests) == sorted(
        f"Say the word output. ({name})" for name in ids
    )


@requires_worker
def test_samples_without_ids_get_their_position_at_prepare(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy_no_ids"))["rows"]
    assert [row["task_input"]["sample_id"] for row in rows] == [1, 2, 3]

    with live_server(tmp_path) as live:
        status, reply = live.run(rows[1])

    assert status == 200
    assert reply["result"]["inspect_samples"][0]["input"] == _prompt(1)


@requires_worker
@pytest.mark.parametrize("samples_per_worker", [1, 2])
def test_every_epoch_of_a_sample_runs_in_its_one_episode_and_the_tasks_reducer_gives_the_reward(
    tmp_path: Path, samples_per_worker: int
):
    count = 8
    attempts = [[expected_reward(f"{_prompt(index)} attempt {epoch}") for epoch in (1, 2)] for index in range(count)]
    # The fixture is only a test of the reducer if some sample's two attempts disagree.
    assert any(first != second for first, second in attempts)

    for reducer, combine in (("max", max), ("mean", lambda pair: sum(pair) / 2)):
        rows = prepare(tmp_path / reducer, toy_ref("toy_epochs"), task_args={"count": count, "reducer": reducer})[
            "rows"
        ]
        with live_server(tmp_path / reducer, samples_per_worker=samples_per_worker, max_workers=1) as live:
            replies = live.run_all(rows)

        for index, (status, reply) in enumerate(replies):
            assert status == 200
            result = reply["result"]
            assert [sample["epoch"] for sample in result["inspect_samples"]] == [1, 2]
            assert result["reward"] == combine(attempts[index])
        assert sorted(request["session"] for request in live.stub.requests) == sorted(
            [f"r{index}" for index in range(count)] * 2
        )


@requires_worker
def test_a_failed_model_call_masks_the_sample_and_is_sent_once(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 2})["rows"]

    with live_server(tmp_path, samples_per_worker=2, max_workers=1) as live:
        live.stub.fault = "500"
        replies = live.run_all(rows)
        live.stub.fault = None
        healthy_status, healthy = live.run(rows[0], "r9")

    for status, reply in replies:
        assert status == 200
        assert reply["result"]["mask_sample"] is True
        assert reply["result"]["failure_kind"] == "model_request_error"
        assert "HTTP [500]" in reply["result"]["failure_reason"]
    # Inspect and the OpenAI SDK did not send the failed request again: retries belong to the Model Server.
    assert len([request for request in live.stub.requests if request["fault"]]) == 2
    # A transient failure does not stop the run, and the repeat of a sample goes to a fresh worker: Inspect runs a
    # sample id once per eval call.
    assert healthy_status == 200
    assert healthy["result"]["mask_sample"] is False
    assert live.server._pool._count == 2


@requires_worker
def test_inspects_own_probe_of_an_unknown_judge_is_filed_under_its_sample_and_never_masks_it(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy_named_judge"), task_args={"count": 1, "judge": "openai/judge-by-name"})[
        "rows"
    ]

    with live_server(tmp_path, judge_model_server=JUDGE) as live:
        # The endpoint refuses the probe, as one that returns no reasoning summaries does, and answers the judge.
        live.stub.fault = "500"
        live.stub.fault_text = "hello, world"
        status, reply = live.run(rows[0])

    assert status == 200
    judge_calls = live.model_calls("judge_model")
    # Inspect's OpenAI client probes a model it does not know once, outside the hooks, then makes the judge call.
    # The probe runs in the sample's own task, so it is filed under the sample's episode like the judge call.
    assert [call["path"] for call in judge_calls] == ["/ng-rollout/r0/v1/responses"] * 2
    assert [call["headers"].get("x-session-id") for call in judge_calls] == ["r0", "r0"]
    result = reply["result"]
    probes = [call for call in result["inspect_model_calls"] if call.get("source") == "inspect_probe"]
    assert [(call["statuses"], call["error"]) for call in probes] == [([500], "HTTP 500")]
    # Inspect expects endpoints to refuse the probe; that says nothing about the sample.
    assert result["mask_sample"] is False


@requires_worker
@pytest.mark.parametrize("samples_per_worker", [1, 2])
def test_a_model_call_the_eval_makes_with_the_openai_sdk_is_filed_under_its_sample(
    tmp_path: Path, samples_per_worker: int
):
    rows = prepare(tmp_path, toy_ref("toy_direct_sdk"), task_args={"count": 2})["rows"]

    # One worker: with two samples at once only the request itself can say which sample made it.
    with live_server(tmp_path, judge_model_server=JUDGE, samples_per_worker=samples_per_worker, max_workers=1) as live:
        replies = live.run_all(rows)

    assert [status for status, _ in replies] == [200, 200]
    direct = [call for call in live.model_calls("judge_model") if call["body"]["model"] == "direct-model"]
    # Each sample's own call carries its own episode, with one sample per worker and with two at once.
    filed = {call["body"]["messages"][0]["content"]: call["path"] for call in direct}
    assert filed == {
        f"Say the word output. ({index})": f"/ng-rollout/r{index}/v1/chat/completions" for index in range(len(rows))
    }
    for index, (_, reply) in enumerate(replies):
        recorded = [call for call in reply["result"]["inspect_model_calls"] if call.get("source") == "direct"]
        assert [(call["model"], call["statuses"], call["error"]) for call in recorded] == [
            ("direct-model", [200], None)
        ]
        assert reply["result"]["mask_sample"] is False


@requires_worker
def test_a_failed_model_call_the_eval_makes_with_the_openai_sdk_masks_the_sample(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy_direct_sdk"), task_args={"count": 1})["rows"]

    with live_server(tmp_path, judge_model_server=JUDGE) as live:
        live.stub.fault = "500"
        live.stub.fault_model = "direct-model"
        status, reply = live.run(rows[0])

    assert status == 200
    result = reply["result"]
    # Inspect recorded no model call for it and may have scored the sample; Gym does not count that score.
    assert result["mask_sample"] is True
    assert result["failure_kind"] == "model_request_error"
    assert "direct-model (HTTP [500])" in result["failure_reason"]
    # The SDK did not send the failed request again.
    assert len([request for request in live.stub.requests if request["fault"]]) == 1


@requires_worker
def test_a_request_that_names_no_episode_is_its_workers_one_running_sample(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy_plain_http"), task_args={"count": 1})["rows"]

    with live_server(tmp_path, judge_model_server=JUDGE) as live:
        status, reply = live.run(rows[0])

    assert status == 200
    (call,) = [call for call in live.model_calls("judge_model") if call["body"]["model"] == "plain-http-model"]
    assert call["path"] == "/ng-rollout/r0/v1/chat/completions"
    assert reply["result"]["mask_sample"] is False
    assert [call["model"] for call in reply["result"]["inspect_model_calls"] if call.get("source") == "direct"] == [
        "plain-http-model"
    ]


@requires_worker
def test_a_request_that_names_no_episode_among_several_samples_masks_each_of_them(tmp_path: Path):
    # Each sample waits before its request, so both are running in the worker when either is made.
    rows = prepare(tmp_path, toy_ref("toy_plain_http"), task_args={"count": 2, "wait": 1.0})["rows"]

    with live_server(tmp_path, judge_model_server=JUDGE, samples_per_worker=2, max_workers=1) as live:
        replies = live.run_all(rows)

    plain = [call for call in live.model_calls("judge_model") if call["body"]["model"] == "plain-http-model"]
    # Gym cannot tell which sample made either request: both are forwarded under no episode, and neither sample's
    # score is counted.
    assert [call["path"] for call in plain] == ["/v1/chat/completions"] * 2
    for status, reply in replies:
        assert status == 200
        assert reply["result"]["mask_sample"] is True
        assert reply["result"]["failure_kind"] == "inspect:model_call_unattributed"
        assert "samples_per_worker=1" in reply["result"]["failure_reason"]


@requires_worker
def test_a_failed_judge_call_masks_a_sample_the_eval_scored_anyway(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy_named_judge"), task_args={"count": 1})["rows"]

    with live_server(tmp_path, judge_model_server=JUDGE) as live:
        live.stub.fault = "503"
        live.stub.fault_model = "gpt-4o-mini"
        status, reply = live.run(rows[0])

    assert status == 200
    result = reply["result"]
    # The scorer caught the judge's error and scored the answer as wrong; Gym does not count that score.
    assert result["inspect_scores"] == {"named_judge": 0.0}
    assert result["mask_sample"] is True
    assert "openai/gpt-4o-mini" in result["failure_reason"]


@requires_worker
def test_a_permanent_endpoint_error_stops_the_run(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 2})["rows"]

    with live_server(tmp_path) as live:
        live.stub.fault = "401"
        status, reply = live.run(rows[0])
        later_status, later_reply = live.run(rows[1], "r1")

    assert status == 503
    assert "model_endpoint_refused" in reply["detail"]
    assert "HTTP 401" in reply["detail"]
    assert_not_admitted(later_status, later_reply, "model_endpoint_refused")
    assert len(live.stub.requests) == 1


@requires_worker
def test_a_context_length_overflow_is_scored_as_inspect_scores_it(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 1})["rows"]

    with live_server(tmp_path) as live:
        live.stub.fault = "400ctx"
        status, reply = live.run(rows[0])

    assert status == 200
    result = reply["result"]
    assert result["mask_sample"] is False
    assert result["reward"] == 0.0
    assert [call["stop_reason"] for call in result["inspect_model_calls"]] == ["model_length"]


@requires_worker
def test_an_error_in_the_evals_own_code_fails_the_episode_without_a_score(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy_crash"))["rows"]

    with live_server(tmp_path) as live:
        status, reply = live.run(rows[0])

    assert status == 200
    assert reply.get("result") is None
    assert reply["failure"]["failure_kind"] == "inspect:sample_error"
    assert reply["failure"]["terminal"] is True
    assert "the eval's own code failed" in reply["failure"]["failure_reason"]


@requires_worker
def test_task_metrics_are_recomputed_by_inspect_from_the_rows(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 6})["rows"]

    # A worker per sample: six workers, six eval calls, and still one set of metrics over all of them.
    with live_server(tmp_path) as live:
        replies = live.run_all(rows)
        assert len({reply["result"]["inspect_header"] for _, reply in replies}) == 1
        assert len(list((tmp_path / "artifacts" / "headers").glob("*.json"))) == 1
        results = [
            {**reply["result"], "_ng_task_index": index, "_ng_rollout_index": 0}
            for index, (_, reply) in enumerate(replies)
        ]
        # A masked row does not count toward the task's metrics.
        results[5] = {**results[5], "mask_sample": True}
        status, metrics = live.post("/aggregate_metrics", {"verify_responses": results})

    assert status == 200
    rewards = [expected_reward(_prompt(index)) for index in range(5)]
    found = metrics["agent_metrics"]
    assert found["inspect/toy/includes/accuracy"] == sum(rewards) / 5
    # The task's grouped metric: accuracy per value of the samples' "group" metadata.
    assert found["inspect/toy/includes/g0"] == sum(rewards[0::2]) / 3
    assert found["inspect/toy/includes/g1"] == sum(rewards[1::2]) / 2
    assert "inspect/toy/includes/stderr" in found
    assert metrics["key_metrics"]["inspect/toy/includes/accuracy"] == found["inspect/toy/includes/accuracy"]
    # Gym's own mean reward is reported next to them.
    assert found["mean/reward"] == sum(rewards) / 5


@requires_worker
def test_no_model_call_is_answered_from_inspects_response_cache(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy_cached"))["rows"]

    # One long-lived worker, the samples one after another: the second prompt equals the first, which is cached.
    with live_server(tmp_path, samples_per_worker=2, max_workers=1) as live:
        first = live.run(rows[0], "r0")
        second = live.run(rows[1], "r1")
        assert live.server._pool._count == 1
    # A worker per sample: the same sample twice.
    with live_server(tmp_path / "single") as single:
        again = [single.run(rows[0], "r0"), single.run(rows[0], "r1")]

    assert [status for status, _ in (first, second, *again)] == [200] * 4
    assert [request["session"] for request in live.stub.requests] == ["r0", "r1"]
    assert [request["session"] for request in single.stub.requests] == ["r0", "r1"]


@requires_worker
def test_a_tool_the_model_calls_runs_in_the_worker_and_both_model_calls_reach_the_model_server(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy_tool_use"))["rows"]

    with live_server(tmp_path) as live:
        status, reply = live.run(rows[0])

    assert status == 200
    result = reply["result"]
    assert result["mask_sample"] is False
    messages = result["inspect_samples"][0]["messages"]
    # The stub asked for add(2, 2); the tool ran in the worker and its result went back to the model.
    assert [message["role"] for message in messages] == ["user", "assistant", "tool", "assistant"]
    assert messages[2]["content"] == "4"
    calls = live.model_calls("policy_model")
    assert [call["headers"]["x-session-id"] for call in calls] == ["r0", "r0"]
    assert [tool["function"]["name"] for tool in calls[0]["body"]["tools"]] == ["add"]


@requires_worker
def test_two_models_that_interact_each_reach_their_own_model_server(tmp_path: Path):
    opponent = {"type": "responses_api_models", "name": "opponent_model"}
    rows = prepare(tmp_path, toy_ref("toy_two_models"), mapped_roles=["opponent"])["rows"]

    with live_server(tmp_path, model_roles={"opponent": opponent}) as live:
        status, reply = live.run(rows[0])

    assert status == 200
    assert reply["result"]["mask_sample"] is False
    assert [call["role"] for call in reply["result"]["inspect_model_calls"]] == ["opponent", None]
    # One call each, both filed under the episode; the model under test saw the opponent's reply.
    assert [call["headers"]["x-session-id"] for call in live.model_calls("opponent_model")] == ["r0"]
    policy = live.model_calls("policy_model")
    assert len(policy) == 1
    assert "Your opponent said:" in policy[0]["body"]["messages"][-1]["content"]


@requires_worker
def test_a_worker_stays_up_and_runs_samples_one_after_another(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 3})["rows"]

    with live_server(tmp_path, max_workers=1) as live:
        replies = live.run_all(rows)
        # The same sample again: each sample is its own eval call, so a repeat needs no other worker.
        repeat_status, repeat = live.run(rows[0], "r9")
        workers_started = live.server._pool._count
        # A late request of the first sample, after two more samples ran in the worker: filed under its own
        # episode, not under a later one.
        late_status, _ = live.post(
            "/model/w1/policy/v1/chat/completions",
            {"model": "policy", "messages": [{"role": "user", "content": "late"}]},
            headers={"x-session-id": "r0"},
        )

    assert [status for status, _ in replies] == [200] * 3
    assert [reply["result"]["reward"] for _, reply in replies] == [expected_reward(_prompt(i)) for i in range(3)]
    assert (repeat_status, repeat["result"]["reward"]) == (200, expected_reward(_prompt(0)))
    # The task loaded once: one worker for all four episodes.
    assert workers_started == 1
    assert late_status == 200
    assert live.client.calls[-1]["path"] == "/ng-rollout/r0/v1/chat/completions"
    assert [request["session"] for request in live.stub.requests] == ["r0", "r1", "r2", "r9", "r0"] or sorted(
        request["session"] for request in live.stub.requests
    ) == ["r0", "r0", "r1", "r2", "r9"]


@requires_worker
def test_a_worker_is_retired_after_its_sample_limit_and_after_a_sample_that_went_wrong(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 3})["rows"]

    with live_server(tmp_path, max_workers=1, worker_max_samples=2) as live:
        for index, row in enumerate(rows):
            assert live.run(row, f"r{index}")[0] == 200
        after_limit = live.server._pool._count
        live.stub.fault = "500"
        failed_status, failed = live.run(rows[0], "r3")
        live.stub.fault = None
        assert live.run(rows[1], "r4")[0] == 200
        after_error = live.server._pool._count

    # Two samples, then a fresh worker for the third.
    assert after_limit == 2
    # The masked sample ran in that second worker; the next sample got a third.
    assert (failed_status, failed["result"]["mask_sample"]) == (200, True)
    assert after_error == 3


@requires_worker
def test_task_metrics_are_computed_per_repeat_and_never_over_pooled_repeats(tmp_path: Path):
    count = 6
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": count})["rows"]

    with live_server(tmp_path, max_workers=1) as live:
        results = []
        for repeat, salt in enumerate(["", "second run"]):
            # The stub answers the second repeat differently, as a model sampled again would.
            live.stub.salt = salt
            for index, row in enumerate(rows):
                status, reply = live.run(row, f"r{index}-{repeat}")
                assert status == 200
                results.append({**reply["result"], "_ng_task_index": index, "_ng_rollout_index": repeat})
        status, metrics = live.post("/aggregate_metrics", {"verify_responses": results})

    assert status == 200
    rewards = [[expected_reward(_prompt(i), salt) for i in range(count)] for salt in ("", "second run")]
    assert rewards[0] != rewards[1]

    def plain_inspect(values: list[float]) -> tuple[float, float]:
        """Accuracy and its standard error as Inspect computes them for one run of the dataset."""
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
        return mean, (variance / len(values)) ** 0.5

    accuracy, stderr = "inspect/toy/includes/accuracy", "inspect/toy/includes/stderr"
    per_repeat = {row["_ng_rollout_index"]: row for row in metrics["repeat_level_metrics"]}
    for repeat in (0, 1):
        # Each repeat's metrics are those of a plain Inspect run with the same outputs.
        assert per_repeat[repeat][accuracy] == pytest.approx(plain_inspect(rewards[repeat])[0])
        assert per_repeat[repeat][stderr] == pytest.approx(plain_inspect(rewards[repeat])[1])
    found = metrics["agent_metrics"]
    assert found[accuracy] == pytest.approx((plain_inspect(rewards[0])[0] + plain_inspect(rewards[1])[0]) / 2)
    assert found[stderr] == pytest.approx((plain_inspect(rewards[0])[1] + plain_inspect(rewards[1])[1]) / 2)
    # Pooling both repeats as twelve independent samples gives another number; that is not what is reported.
    pooled = plain_inspect(rewards[0] + rewards[1])
    assert found[stderr] != pytest.approx(pooled[1])
    assert all(per_repeat[repeat][stderr] != pytest.approx(pooled[1]) for repeat in (0, 1))
    # The spread across repeats is reported the way Gym reports any repeated metric.
    spread = [key for key in found if key.endswith(accuracy) and key != accuracy]
    assert spread


@requires_worker
def test_a_judge_other_than_the_evals_default_labels_the_result_as_not_comparable(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy_named_judge"), task_args={"count": 1})["rows"]
    # The judge Model Server answers with another model than the one the eval names (gpt-4o-mini).
    serves_other = {"judge_model": {"responses_api_models": {"openai_model": {"openai_model": "some/other-judge"}}}}
    serves_same = {
        "judge_model": {"responses_api_models": {"openai_model": {"openai_model": "azure/openai/gpt-4o-mini"}}}
    }

    with live_server(tmp_path / "same", global_config=serves_same, judge_model_server=JUDGE) as live:
        _, same = live.run(rows[0])
    with live_server(tmp_path / "other", global_config=serves_other, judge_model_server=JUDGE) as live:
        _, other = live.run(rows[0])
        result = {**other["result"], "_ng_task_index": 0, "_ng_rollout_index": 0}
        _, metrics = live.post("/aggregate_metrics", {"verify_responses": [result]})
    with live_server(tmp_path / "flag", judge_model_server=JUDGE, judge_override=True) as live:
        _, flagged = live.run(rows[0])

    # The eval's own judge under a provider prefix is still the eval's default.
    assert same["result"]["not_comparable_reasons"] == []
    assert other["result"]["not_comparable_reasons"] == [
        "the eval's judge 'gpt-4o-mini' was answered by 'some/other-judge'"
    ]
    assert metrics["key_metrics"]["inspect/comparability"].startswith("not comparable with published scores: ")
    assert flagged["result"]["not_comparable_reasons"] == ["the judge was overridden (judge_override)"]


@requires_worker
def test_more_episodes_than_workers_wait_for_a_worker_and_none_is_lost(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 6})["rows"]

    # Twelve episodes at once on two workers: the workers are still starting when most episodes arrive.
    with live_server(tmp_path, max_workers=2) as live:
        replies = live.run_all(rows + rows)
        workers_started = live.server._pool._count

    assert [status for status, _ in replies] == [200] * 12
    assert [reply["result"]["reward"] for _, reply in replies] == [expected_reward(_prompt(i)) for i in range(6)] * 2
    assert workers_started == 2
    assert len(live.stub.requests) == 12


@requires_worker
def test_in_batched_mode_a_sample_starts_while_another_is_still_running(tmp_path: Path):
    import threading
    import time

    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 2})["rows"]

    with live_server(tmp_path, samples_per_worker=2, max_workers=1) as live:
        live.stub.slow_text, live.stub.slow_seconds = "(0)", 8.0
        slow: list[tuple[int, dict]] = []
        thread = threading.Thread(target=lambda: slow.append(live.run(rows[0], "r0")))
        thread.start()
        # Wait until the slow sample's model call is in flight, then send a second sample to the same worker.
        deadline = time.time() + 60
        while not live.stub.requests and time.time() < deadline:
            time.sleep(0.05)
        started = time.time()
        status, reply = live.run(rows[1], "r1")
        waited = time.time() - started
        slow_done_first = bool(slow)
        thread.join()

    assert status == 200
    assert reply["result"]["reward"] == expected_reward(_prompt(1))
    # The second sample did not wait for the first to finish.
    assert not slow_done_first
    assert waited < 6
    assert slow[0][0] == 200
    assert live.server._pool._count == 1


@requires_worker
def test_an_episode_already_running_keeps_its_clean_result_when_the_run_stops(tmp_path: Path):
    import threading
    import time

    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 2})["rows"]

    with live_server(tmp_path, max_workers=2) as live:
        live.stub.slow_text, live.stub.slow_seconds = "(0)", 4.0
        running: list[tuple[int, dict]] = []
        thread = threading.Thread(target=lambda: running.append(live.run(rows[0], "r0")))
        thread.start()
        deadline = time.time() + 60
        while not live.stub.requests and time.time() < deadline:
            time.sleep(0.05)
        # Something else stops the run while r0's model call is in flight.
        live.post("/model/w9/policy/v1/chat/completions", {"model": "policy"}, headers={"x-session-id": "gone"})
        refused_status, refused = live.run(rows[1], "r1")
        thread.join()

    # The request that stopped the run was no open episode's, so the next /run returns the stop.
    assert refused_status == 503
    assert "model_not_routed" in refused["detail"]
    # r0 itself was fine: its finished work is not thrown away.
    assert running[0][0] == 200
    assert running[0][1]["result"]["reward"] == expected_reward(_prompt(0))


def test_the_server_refuses_to_run_as_several_processes(tmp_path: Path):
    with live_server(tmp_path, worker_python=Path("/nonexistent/python")) as live:
        reason = live.server.multiple_workers_unsupported_reason()
    assert "one process" in reason


@requires_worker
def test_a_refused_model_id_stops_the_run_and_the_message_names_the_model(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 1})["rows"]
    serves = {"policy_model": {"responses_api_models": {"openai_model": {"openai_model": "vendor/no-such-model"}}}}

    with live_server(tmp_path, global_config=serves) as live:
        # The endpoint refuses the id with a 403 and an empty body, so the reply itself explains nothing.
        live.stub.fault = "403empty"
        status, reply = live.run(rows[0])

    assert status == 503
    assert "Model Server 'policy_model' (model 'vendor/no-such-model') answered HTTP 403." in reply["detail"]
    assert "the model id" in reply["detail"]


@requires_worker
def test_a_load_failure_that_may_clear_fails_its_episode_until_it_has_repeated_three_times(tmp_path: Path):
    marker = tmp_path / "dataset-is-reachable"
    marker.write_text("")
    rows = prepare(tmp_path, toy_ref("toy_flaky_load"), task_args={"marker": str(marker)})["rows"]

    # A worker per sample, so every episode loads the task.
    with live_server(tmp_path, max_workers=1, worker_max_samples=1) as live:
        marker.unlink()
        once_status, once = live.run(rows[0], "r0")
        marker.write_text("")
        cleared_status, cleared = live.run(rows[0], "r1")
        marker.unlink()
        statuses = [live.run(rows[1], f"r{2 + attempt}") for attempt in range(3)]

    # One failure fails only its episode, and not for good: the collector tries the row again.
    assert once_status == 200
    assert once["failure"]["terminal"] is False
    assert "closed the connection" in once["failure"]["failure_reason"]
    # A sample that ran in between starts the count again.
    assert cleared_status == 200 and cleared["result"]["mask_sample"] is False
    assert [status for status, _ in statuses] == [200, 200, 503]
    assert "task_load_failed" in statuses[2][1]["detail"]
    assert "3 times in a row" in statuses[2][1]["detail"]


@requires_worker
def test_a_dotenv_file_above_the_results_folder_never_reaches_eval_code(tmp_path: Path):
    # Inspect loads the first .env it finds from the worker's folder upwards; this one is in a folder above both
    # the folder prepare works in and the server's artifacts folder.
    (tmp_path / ".env").write_text("PLANTED_BY_DOTENV=secret\n")
    rows = prepare(tmp_path, toy_ref("toy_reads_environment"), task_args={"name": "PLANTED_BY_DOTENV"})["rows"]

    with live_server(tmp_path) as live:
        status, reply = live.run(rows[0])

    assert status == 200
    assert reply["result"]["inspect_samples"][0]["scores"]["variable_is_unset"]["answer"] is None
    assert reply["result"]["reward"] == 1.0


@pytest.mark.parametrize(
    "task, settings",
    [
        # A task file, which is not a reviewed package.
        (toy_ref("toy"), {}),
        # A task of the curated suite, with a package added to the environment Gym builds for it.
        ("inspect:inspect_evals/bbq", {"worker_packages": ["some-plugin"]}),
    ],
)
def test_the_server_builds_no_worker_environment_before_the_trust_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: str, settings: dict
):
    import environment_servers.inspect.app as app_module

    built = []
    monkeypatch.setattr(app_module, "ensure_worker_python", lambda packages: built.append(packages))
    row = {
        "task_id": {"taskset": "t", "task_id": "1"},
        "task_input": {"task": task, "sample_id": 1, "sample_hash": "0" * 64},
    }

    with live_server(tmp_path, worker_python=None, trust_unreviewed_packages=False, **settings) as live:
        status, reply = live.run(row)

    assert status == 503
    assert "untrusted_package" in reply["detail"]
    # Building the environment would install the package, which runs its build code on this machine.
    assert built == []


@requires_worker
def test_a_metric_one_repeat_lacks_is_not_reported_as_the_runs(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 3})["rows"]

    with live_server(tmp_path, max_workers=1) as live:
        results = []
        for repeat in (0, 1):
            for index, row in enumerate(rows):
                _, reply = live.run(row, f"r{index}-{repeat}")
                results.append({**reply["result"], "_ng_task_index": index, "_ng_rollout_index": repeat})
        # The one sample of group g1 is masked in the second repeat, so that repeat has no g1 accuracy.
        results[4] = {**results[4], "mask_sample": True}
        status, metrics = live.post("/aggregate_metrics", {"verify_responses": results})

    assert status == 200
    # One repeat's value is not published as the run's, under any key.
    assert not [name for name in {**metrics["key_metrics"], **metrics["agent_metrics"]} if name.endswith("/g1")]
    assert all("inspect/toy/includes/g1" not in row for row in metrics["repeat_level_metrics"])
    # A metric every repeat has is reported as before.
    assert "inspect/toy/includes/g0" in metrics["key_metrics"]
    assert all("inspect/toy/includes/g0" in row for row in metrics["repeat_level_metrics"])


@requires_worker
@pytest.mark.parametrize("samples_per_worker", [1, 2])
def test_an_eval_that_shuffles_without_a_seed_builds_the_same_samples_in_prepare_and_in_every_worker(
    tmp_path: Path, samples_per_worker: int
):
    prepared = prepare(tmp_path, toy_ref("toy_unseeded_shuffle"))
    again = prepare(tmp_path / "again", toy_ref("toy_unseeded_shuffle"))
    other_seed = prepare(tmp_path / "other", toy_ref("toy_unseeded_shuffle"), load_seed=7)
    rows = prepared["rows"]

    # Two workers, so the task is loaded more than once after prepare.
    with live_server(tmp_path, samples_per_worker=samples_per_worker, max_workers=2) as live:
        replies = live.run_all(rows)
        seeded_status, seeded = live.run(other_seed["rows"][0], "r9")

    def ids_and_hashes(message: dict) -> list[tuple[str, str]]:
        return [(row["task_input"]["sample_id"], row["task_input"]["sample_hash"]) for row in message["rows"]]

    # Every load starts from the same seed: the ids and hashes of two prepares are equal, in order.
    assert ids_and_hashes(prepared) == ids_and_hashes(again)
    # The seed is what decides them: another seed gives other samples.
    assert set(ids_and_hashes(prepared)).isdisjoint(ids_and_hashes(other_seed))
    # Each worker found every sample as prepare hashed it; without the seed the first one would stop the run.
    assert [status for status, _ in replies] == [200] * len(rows)
    assert all(reply["result"]["mask_sample"] is False for _, reply in replies)
    assert {reply["result"]["inspect_run"]["load_seed"] for _, reply in replies} == {0}
    # A row carries the seed it was prepared with, and the worker that runs it loads the task with that seed.
    assert seeded_status == 200
    assert seeded["result"]["inspect_run"]["load_seed"] == 7


@requires_worker
def test_random_draws_at_run_time_differ_between_workers_samples_and_repeats(tmp_path: Path):
    prepared = prepare(tmp_path, toy_ref("toy_draws"), task_args={"count": 4})
    rows = prepared["rows"]
    assert rows, prepared

    # Four workers load the task with the same seed, then each runs a sample and a repeat of it.
    with live_server(tmp_path, max_workers=4) as live:
        first = live.run_all(rows)
        repeats = [live.run(row, f"repeat{index}") for index, row in enumerate(rows)]
        workers_started = live.server._pool._count

    drawn = [
        reply["result"]["inspect_samples"][0]["scores"]["draws_at_run_time"]["answer"] for _, reply in first + repeats
    ]
    assert workers_started > 1
    # The load seed fixes how the samples are built, not what the eval draws afterwards: as in plain Inspect,
    # no two samples, workers or repeats see the same numbers.
    python_draws = [answer.split()[0] for answer in drawn]
    numpy_draws = [answer.split()[1] for answer in drawn]
    assert len(set(python_draws)) == 8
    assert len(set(numpy_draws)) == 8


@requires_worker
def test_one_failed_load_seen_by_several_workers_at_once_counts_once(tmp_path: Path):
    marker = tmp_path / "dataset-is-reachable"
    marker.write_text("")
    rows = prepare(tmp_path, toy_ref("toy_flaky_load"), task_args={"marker": str(marker)})["rows"]

    with live_server(tmp_path, max_workers=3) as live:
        marker.unlink()
        # Three workers load the task at the same moment and meet the same failure.
        together = live.run_all(rows)
        second = live.run(rows[0], "r10")
        third = live.run(rows[0], "r11")

    # That is one failed attempt, not three in a row: the run goes on.
    assert [status for status, _ in together] == [200, 200, 200]
    assert all(reply["failure"]["terminal"] is False for _, reply in together)
    assert second[0] == 200
    # Two more attempts, one after the other, make three in a row.
    assert third[0] == 503
    assert "3 times in a row" in third[1]["detail"]


@requires_worker
def test_model_calls_to_this_server_never_go_through_a_proxy_the_environment_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import socket
    import threading

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    listener.settimeout(0.2)
    connections: list[bytes] = []
    done = threading.Event()

    def accept() -> None:
        while not done.is_set():
            try:
                connection, _ = listener.accept()
            except TimeoutError:
                continue
            connections.append(connection.recv(200))
            connection.close()

    thread = threading.Thread(target=accept, daemon=True)
    thread.start()
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 1})["rows"]
    proxy = f"http://127.0.0.1:{listener.getsockname()[1]}"
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        monkeypatch.setenv(name, proxy)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)

    try:
        with live_server(tmp_path) as live:
            status, reply = live.run(rows[0])
    finally:
        done.set()
        thread.join(2)
        listener.close()

    # The worker's model calls, and its start-up check, reached this server directly.
    assert connections == []
    assert status == 200
    assert reply["result"]["reward"] == expected_reward(_prompt(0))


@requires_worker
def test_a_judge_named_for_the_judge_model_server_gets_one_chat_completions_request(tmp_path: Path):
    judge = "openai-api/gymjudge/some-vendor/some-judge"
    rows = prepare(tmp_path, toy_ref("toy_named_judge"), task_args={"count": 1, "judge": judge})["rows"]

    with live_server(tmp_path, judge_model_server=JUDGE) as live:
        status, reply = live.run(rows[0])

    assert status == 200
    (call,) = live.model_calls("judge_model")
    # One request, in the shape an OpenAI-compatible endpoint serves for any model, under the sample's episode.
    assert call["path"] == "/ng-rollout/r0/v1/chat/completions"
    assert call["body"]["model"] == "some-vendor/some-judge"
    assert "messages" in call["body"] and "input" not in call["body"]
    assert reply["result"]["mask_sample"] is False


@requires_worker
def test_an_eval_that_builds_a_model_while_it_loads_prepares_and_runs_with_no_key_in_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "AZUREAI_OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    prepared = prepare(tmp_path, toy_ref("toy_model_at_load"))
    assert prepared["type"] == "prepared", prepared

    with live_server(tmp_path, judge_model_server=JUDGE) as live:
        status, reply = live.run(prepared["rows"][0])

    assert status == 200
    assert reply["result"]["reward"] == expected_reward(_prompt(0))


@requires_worker
def test_a_call_answered_from_the_samples_own_cache_is_listed_as_cached(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy_repeats_a_call"))["rows"]

    with live_server(tmp_path) as live:
        status, reply = live.run(rows[0])

    assert status == 200
    calls = reply["result"]["inspect_model_calls"]
    # Three model calls in the sample, two requests: the repeat was answered from the sample's cache, as plain
    # Inspect answers it.
    assert [call["cached"] for call in calls] == [False, True, False]
    assert [len(call["request_ids"]) for call in calls] == [1, 0, 1]
    assert len(live.stub.requests) == 2
    assert reply["result"]["mask_sample"] is False


@requires_worker
@pytest.mark.parametrize("strict_tools", [None, True])
def test_tools_are_marked_strict_only_when_the_run_asks_for_the_model_under_test_and_a_judge(
    tmp_path: Path, strict_tools: bool | None
):
    rows = prepare(tmp_path, toy_ref("toy_judge_with_tool"))["rows"]
    settings = {} if strict_tools is None else {"strict_tools": strict_tools}

    with live_server(tmp_path, judge_model_server=JUDGE, **settings) as live:
        status, reply = live.run(rows[0])

    assert status == 200 and reply["result"]["mask_sample"] is False
    expected = bool(strict_tools)
    # Off by default: an endpoint that follows OpenAI's strict mode refuses a tool with an optional parameter.
    policy_calls = live.model_calls("policy_model")
    assert policy_calls and all(
        [tool["function"]["strict"] for tool in call["body"]["tools"]] == [expected] for call in policy_calls
    )
    # The judge is looked up by name by the eval's own code: no argument of Gym's reaches it, the setting does.
    [judge_call] = live.model_calls("judge_model")
    assert judge_call["body"]["model"] == "some-judge"
    assert [tool["function"]["strict"] for tool in judge_call["body"]["tools"]] == [expected]


@requires_worker
def test_a_judge_the_eval_builds_while_its_task_loads_sends_once_and_without_strict_tools(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy_judge_built_at_load"))["rows"]

    with live_server(tmp_path, judge_model_server=JUDGE) as live:
        status, reply = live.run(rows[0])
        live.stub.fault, live.stub.fault_model = "500", "early-judge"
        failed_status, failed = live.run(rows[0], "r1")

    assert status == 200 and reply["result"]["mask_sample"] is False
    # A client keeps the defaults it was built with, so they are set before the task loads.
    judge_calls = live.model_calls("judge_model")
    assert judge_calls[0]["body"]["model"] == "early-judge"
    assert [tool["function"]["strict"] for tool in judge_calls[0]["body"]["tools"]] == [False]
    # The failed judge request was not sent again by the SDK: retries belong to the Model Server.
    assert failed_status == 200 and failed["result"]["failure_kind"] == "model_request_error"
    assert len([request for request in live.stub.requests if request["fault"]]) == 1


@requires_worker
def test_a_stop_that_no_open_episode_met_is_returned_by_the_first_run_request_after_it(tmp_path: Path):
    from environment_servers.inspect.inspect_worker.precheck import Finding

    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 2})["rows"]

    with live_server(tmp_path, max_workers=1) as live:
        # As when the model request that met the stop came late, from an episode whose /run had already returned.
        live.server._stopped_episodes.add("ended-earlier")
        live.server._stop = Finding("model_endpoint_refused", "Model Server 'policy_model' answered HTTP 401.")
        first_status, first = live.run(rows[0], "r0")
        second_status, second = live.run(rows[1], "r1")

    # One /run returns the stop, which ends the collector's run; the rows after it are not admitted.
    assert first_status == 503
    assert "model_endpoint_refused" in first["detail"]
    assert_not_admitted(second_status, second, "model_endpoint_refused")
    assert live.stub.requests == []


@requires_worker
def test_a_stop_a_worker_reports_is_returned_by_its_own_episode_and_not_by_a_run_request_that_arrives_first(
    tmp_path: Path,
):
    from types import SimpleNamespace

    from environment_servers.inspect.app import _Episode

    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 1})["rows"]

    with live_server(tmp_path, max_workers=1) as live:
        # An episode is open in worker w1 when that worker reports a failure that stops the run.
        live.server._episodes["open"] = _Episode(key="open", worker_id="w1")
        live.server._worker_message(
            SimpleNamespace(worker_id="w1"),
            {"type": "fatal", "code": "sample_hash_mismatch", "message": "The sample changed."},
        )
        # A /run that arrives before the open episode has returned.
        status, reply = live.run(rows[0], "r0")
        met_the_stop = set(live.server._stopped_episodes)
        aggregate_status, metrics = live.post(
            "/aggregate_metrics",
            {"verify_responses": [{"task": toy_ref("toy"), "sample_id": "q0", "mask_sample": True, "reward": 0.0}]},
        )
        live.server._episodes.pop("open")

    # The open episode's own /run returns the stop; this one is answered as not run.
    assert met_the_stop == {"open"}
    assert_not_admitted(status, reply, "sample_hash_mismatch")
    # The aggregate says the run stopped, whether or not any /run returned it.
    assert aggregate_status == 200
    assert "sample_hash_mismatch" in metrics["agent_metrics"]["inspect/run_stopped"]
    assert metrics["key_metrics"]["inspect/run_stopped"] == metrics["agent_metrics"]["inspect/run_stopped"]
