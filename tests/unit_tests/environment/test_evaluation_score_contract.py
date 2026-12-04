# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import math
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from pydantic import BaseModel, ValidationError

from nemo_gym.config.config_types import ConfigError
from nemo_gym.core.evaluation_score import EvaluationScore
from nemo_gym.core.responses_api_types import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.environment import comparison, onboarding
from nemo_gym.environment.manifest import EnvironmentManifest, manifest_json_schema
from nemo_gym.metrics.reward_profile import RewardProfiler, compute_aggregate_metrics
from nemo_gym.server_runtime.base_resources_server import BaseVerifyResponse
from nemo_gym.verification.evaluation_fixture import exercise_evaluation_fixture
from nemo_gym.verification.verifier_fixture import VerifierFixture, VerifierFixtureError
from tests.unit_tests.environment.test_environment_manifest import _manifest


VALUES = (0, 27, 2**200 + 1, 1.5e308, float("inf"), float("-inf"), float("nan"), -0.0)


class _CodecResponse(BaseModel):
    reward: EvaluationScore


@pytest.mark.parametrize("value", VALUES)
def test_isolated_codec_asgi_and_standard_json_without_runtime_admission(value):
    score = EvaluationScore.from_number(value)
    app = FastAPI()

    @app.get("/verify", response_model=_CodecResponse)
    def verify():
        return _CodecResponse(reward=score)

    with TestClient(app) as client:
        reply = client.get("/verify")
    assert reply.status_code == 200
    decoded = EvaluationScore.model_validate(reply.json()["reward"])
    assert decoded == score
    restored = decoded.to_number()
    if type(value) is int:
        assert type(restored) is int and restored == value
    else:
        assert struct.pack("!d", restored) == struct.pack("!d", value)
    assert json.loads(json.dumps(reply.json(), allow_nan=False))["reward"] == score.model_dump()
    with pytest.raises(TypeError):
        float(decoded)


def test_legacy_float_wire_control_does_not_masquerade_as_lossless_support():
    response = BaseVerifyResponse(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="synthetic"),
        response=NeMoGymResponse.model_construct(id="synthetic", output=[]),
        reward=float("inf"),
    )
    assert math.isinf(response.reward)
    assert json.loads(response.model_dump_json())["reward"] is None
    assert EvaluationScore.from_number(float("inf")).to_number() == float("inf")


@pytest.mark.parametrize("value", [True, "27", None])
def test_score_rejects_non_numeric_values(value):
    with pytest.raises(TypeError):
        EvaluationScore.from_number(value)


@pytest.mark.parametrize("encoding,value", [("integer", "01"), ("integer", "1.0"), ("float64", "ff")])
def test_score_rejects_ambiguous_or_partial_encodings(encoding, value):
    with pytest.raises(ValidationError):
        EvaluationScore(encoding=encoding, value=value)


def test_manifest_round_trip_and_normalized_comparison_fail_closed(tmp_path, monkeypatch):
    raw = _manifest(kind="benchmark")
    raw["reward"] = {"mode": "evaluation_only"}
    manifest = EnvironmentManifest.model_validate(raw)
    assert Draft202012Validator(manifest_json_schema()).is_valid(raw)
    assert manifest.reward.model_dump() == {"mode": "evaluation_only"}
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(raw))
    monkeypatch.setattr(comparison, "resolve_catalog_entry", lambda *a, **kw: SimpleNamespace(manifest_path=path))
    with pytest.raises(ConfigError, match="evaluation-only"):
        comparison.resolve_benchmark_reward_metric("synthetic")
    for forbidden in ({"range": [0, 1]}, {"higher_is_better": False}):
        invalid = raw | {"reward": raw["reward"] | forbidden}
        with pytest.raises(ValidationError):
            EnvironmentManifest.model_validate(invalid)
        assert not Draft202012Validator(manifest_json_schema()).is_valid(invalid)


def test_aggregation_preserves_category_values_and_never_profiles_evaluation_as_reward():
    rows = [
        {"reward": EvaluationScore.from_number(value).model_dump(), "_ng_task_index": i, "_ng_rollout_index": 0}
        for i, value in enumerate(VALUES)
    ]
    original = copy.deepcopy(rows)

    def reducer(tasks):
        return {f"category-{i}/raw": task[0]["reward"] for i, task in enumerate(tasks)}

    result = compute_aggregate_metrics(rows, compute_metrics_fn=reducer, get_key_metrics_fn=dict)
    saved = json.loads(result.model_dump_json())
    for i, value in enumerate(VALUES):
        metric = saved["agent_metrics"][f"category-{i}/raw"]
        if (type(value) is float and not math.isfinite(value)) or (
            type(value) is int and not -(2**63) <= value < 2**64
        ):
            assert EvaluationScore.model_validate(metric) == EvaluationScore.from_number(value)
        else:
            assert type(metric) is type(value) and metric == value
    assert not any(key.startswith("mean/") for key in result.agent_metrics)
    assert rows == original
    with pytest.raises(ValueError, match="optimization"):
        RewardProfiler().profile_from_data([], rows)
    with pytest.raises(ValueError, match="metric reducer"):
        compute_aggregate_metrics(rows)
    with pytest.raises(ValueError, match="optimization"):
        compute_aggregate_metrics(rows + [{"reward": 0.0}])


def test_native_finite_metric_mean_and_count_keep_existing_numeric_wire():
    rows = [{"reward": EvaluationScore.from_number(1.0).model_dump()}]
    result = compute_aggregate_metrics(
        rows,
        compute_metrics_fn=lambda _: {"mean": 1.0, "count": 1, "missing": float("nan")},
        get_key_metrics_fn=dict,
    )
    saved = json.loads(result.model_dump_json())
    for section in ("agent_metrics", "key_metrics"):
        assert type(saved[section]["mean"]) is float and saved[section]["mean"] == 1.0
        assert type(saved[section]["count"]) is int and saved[section]["count"] == 1
        assert EvaluationScore.model_validate(saved[section]["missing"]) == EvaluationScore.from_number(float("nan"))


class _Request(BaseModel):
    outcome: str


def _evaluation_fixture(tmp_path: Path) -> VerifierFixture:
    cases = [
        {
            "name": str(i),
            "kind": "score",
            "request": {"outcome": str(i)},
            "expected_reward": EvaluationScore.from_number(value).model_dump(),
        }
        for i, value in enumerate(VALUES)
    ]
    cases.append(
        {"name": "bad", "kind": "malformed", "request": {"outcome": "bad"}, "expected_error": "synthetic malformed"}
    )
    path = tmp_path / "cases.jsonl"
    path.write_text("".join(json.dumps(case, allow_nan=False) + "\n" for case in cases))

    def invoke(_server, request):
        if request.outcome == "bad":
            raise ValueError("synthetic malformed")
        return {"reward": EvaluationScore.from_number(VALUES[int(request.outcome)])}

    return VerifierFixture(server_factory=object, request_model=_Request, cases_path=path, invoke=invoke)


@pytest.mark.asyncio
async def test_exact_fixture_missing_extrema_is_valid_but_wrong_scores_and_raw_scalars_fail(tmp_path):
    fixture = _evaluation_fixture(tmp_path)
    cases = await exercise_evaluation_fixture(fixture, determinism="unknown")
    assert len(cases) == len(VALUES) + 1
    with pytest.raises(VerifierFixtureError, match="reviewed"):
        await exercise_evaluation_fixture(fixture, determinism="unknown", update_expected=True)
    wrong = VerifierFixture(
        object, _Request, fixture.cases_path, invoke=lambda *_: {"reward": EvaluationScore.from_number(0)}
    )
    with pytest.raises(VerifierFixtureError, match="mismatch"):
        await exercise_evaluation_fixture(wrong, determinism="unknown")
    raw = VerifierFixture(object, _Request, fixture.cases_path, invoke=lambda *_: {"reward": 0.0})
    with pytest.raises(VerifierFixtureError, match="explicit EvaluationScore"):
        await exercise_evaluation_fixture(raw, determinism="unknown")


@pytest.mark.asyncio
async def test_actual_onboarding_dispatch_and_report_json_preserve_scores(tmp_path, monkeypatch):
    from tests.unit_tests.environment.test_environment_validation import _asset

    fixture = _evaluation_fixture(tmp_path)
    manifest = _asset(tmp_path, kind="benchmark")
    raw = yaml.safe_load(manifest.read_text())
    raw["determinism"] = "unknown"
    raw["reward"] = {"mode": "evaluation_only"}
    manifest.write_text(yaml.safe_dump(raw))
    config = manifest.parent / "config.yaml"
    monkeypatch.setattr(onboarding, "_resources_server_app", lambda *_: (tmp_path / "app.py", tmp_path, tmp_path))
    spec = onboarding.prepare_verifier_run(
        SimpleNamespace(manifest_path=manifest, config_path=config),
    )
    assert spec.reward_range is None and spec.higher_is_better is None
    monkeypatch.setattr(onboarding, "_import_resources_server", lambda *_: SimpleNamespace(VERIFIER_FIXTURE=fixture))
    report = await onboarding.exercise_verifier_run(spec)
    reloaded = onboarding.VerifierReport.from_dict(json.loads(json.dumps(report.to_dict(), allow_nan=False)))
    assert reloaded == report


@pytest.mark.asyncio
async def test_seeded_exact_fixture_requires_and_checks_fresh_server_reseeding(tmp_path):
    fixture = _evaluation_fixture(tmp_path)
    with pytest.raises(VerifierFixtureError, match="determinism cases"):
        await exercise_evaluation_fixture(fixture, determinism="seeded")
    case = {
        "name": "seeded",
        "kind": "determinism",
        "request": {"outcome": "2"},
        "expected_reward": EvaluationScore.from_number(VALUES[2]).model_dump(),
    }
    with fixture.cases_path.open("a") as stream:
        stream.write(json.dumps(case) + "\n")
    with pytest.raises(VerifierFixtureError, match="reseed adapter"):
        await exercise_evaluation_fixture(fixture, determinism="seeded")
    reseeded = []
    fixture = VerifierFixture(
        fixture.server_factory,
        fixture.request_model,
        fixture.cases_path,
        invoke=fixture.invoke,
        reseed=lambda server, request: reseeded.append((server, request.outcome)),
    )
    report = await exercise_evaluation_fixture(fixture, determinism="seeded")
    assert len(reseeded) == 2 and reseeded[0][0] is not reseeded[1][0]
    assert report[-1].observed_rewards == (EvaluationScore.from_number(VALUES[2]),) * 2


def test_runtime_and_store_reject_tags_until_trusted_manifest_binding_exists(tmp_path):
    import orjson

    from nemo_gym.rollouts.rollout_collection import _CompletedRollout, _normalize_rollout_outcome, _shard_record
    from nemo_gym.rollouts.rollout_recovery import RunManifest
    from nemo_gym.rollouts.rollout_store import RolloutStore

    row = {"_ng_task_index": 0, "_ng_rollout_index": 0, "agent_ref": {"name": "synthetic"}}
    source = tmp_path / "inputs.jsonl"
    source.write_bytes(orjson.dumps(row) + b"\n")

    def prepare():
        return [row], RunManifest.create(source, [row], {}, {"synthetic": {"responses_api_agents": {"impl": {}}}})

    path = tmp_path / "rollouts.jsonl"
    score = EvaluationScore.from_number(2**200 + 1)
    with RolloutStore.start_or_resume(path, prepare, resume=False) as store:
        allocated = store.pending(3)[0]
        store.record_dispatch(allocated)
        reply = {"reward": score.model_dump(), "response": {}, "reward_mode": "evaluation_only"}
        with pytest.raises(ValueError):
            _normalize_rollout_outcome(allocated, copy.deepcopy(reply))
        with pytest.raises(ValidationError):
            BaseVerifyResponse(
                responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="synthetic"),
                response=NeMoGymResponse.model_construct(id="synthetic", output=[]),
                reward=score,
            )
        with pytest.raises(ConfigError, match="trusted manifest binding"):
            _shard_record(
                _CompletedRollout(allocated, reply, None),
                run_id=store.manifest.run_id,
                global_config={},
                agent_name=None,
            )
        # Exercise a direct writer bypass as well as the earlier shard guard.
        result = allocated | reply
        with pytest.raises(ConfigError, match="trusted manifest binding"):
            store.record_outcome(result)
        assert not store.settled(allocated)
        assert path.read_bytes() == b""
    recovered = RolloutStore.read(path).selected("success")
    assert recovered == []
    # A pre-repair saved artifact must not bypass admission through read/resume.
    path.write_bytes(orjson.dumps(result) + b"\n")
    with pytest.raises(ConfigError, match="trusted manifest binding"):
        RolloutStore.read(path)
    for invalid in (float("inf"), {"kind": "evaluation_score", "encoding": "float64", "value": "no"}):
        with pytest.raises(ValueError):
            _normalize_rollout_outcome(allocated, {"response": {}, "reward": invalid})


@pytest.mark.asyncio
async def test_manual_aggregation_rejects_saved_tag_before_any_server_contact(monkeypatch):
    from nemo_gym.rollouts.rollout_collection import RolloutCollectionHelper

    def unexpected_contact(_self):
        pytest.fail("Unbound saved score must be rejected before constructing a server client")

    monkeypatch.setattr(RolloutCollectionHelper, "setup_server_client", unexpected_contact)
    with pytest.raises(ConfigError, match="trusted manifest binding"):
        await RolloutCollectionHelper()._aggregate_entries(
            [{"reward": EvaluationScore.from_number(0).model_dump()}], []
        )
