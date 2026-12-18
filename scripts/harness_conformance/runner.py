# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Launch, witness, and inspect isolated episodes for the local conformance suite."""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

from scripts.check_suites.process import run_process as run_worker

from nemo_gym.config import ConfigError
from nemo_gym.rollouts import harness_capabilities
from nemo_gym.rollouts.harness_capabilities import (
    NAMES,
    EvidenceScope,
    PriorityTier,
    Results,
    digest_file,
    gate_passes,
    inspect_behavior,
    inspect_bundle,
    inspect_compaction,
    inspect_health,
    inspect_record,
    json_rows,
    render_matrices,
)

from .episode import HARNESSES, _settings
from .scenarios import SCENARIOS, SUITE, Scenario, suite_manifest


ROOT = Path(__file__).resolve().parents[2]


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _fingerprint(request: dict, status: int, response: dict) -> str:
    # Gym's Chat SSE decoder omits the provider's optional creation clock.
    response = dict(response or {})
    if response.get("object") == "chat.completion":
        response.pop("created", None)
    return hashlib.sha256(_json([request, status, response]).encode()).hexdigest()


def run_process(command: list[str], *, directory: Path, timeout: float) -> dict:
    """Run one episode worker against this checkout, logging to the scenario directory."""
    # Probe the checkout being reported, even when another editable Gym or
    # extra component root is present in the caller's environment.
    env = {**os.environ, "PYTHONPATH": str(ROOT), "NEMO_GYM_EXTRA_ROOTS": str(ROOT)}
    return run_worker(command, cwd=ROOT, env=env, log_path=directory / "episode.log", timeout=timeout)


def inspect_episode(scenario: Scenario, directory: Path, execution: dict) -> dict:
    """Inspect artifacts, behavior and health independently of process exit status."""
    witness_path = directory / "witness.json"
    witness = json.loads(witness_path.read_text()) if witness_path.exists() else None
    rollouts_path = directory / "rollouts.jsonl"
    failures_path = directory / "rollouts_failures.jsonl"
    health_report = directory / "health" / "quality_summary.json"

    bundle = rollouts_path
    records = list(json_rows(bundle)) if bundle.exists() else []
    if not records and scenario.terminal_error and failures_path.is_file():
        # A terminal model error fails the episode, so its evidence is retained in the failures file.
        bundle = failures_path
        records = list(json_rows(bundle))

    record = records[0][1] if len(records) == 1 else None
    if record is not None and bundle == rollouts_path:
        delivery = "rollout"
    elif failures_path.exists() and failures_path.stat().st_size:
        delivery = "failure_record"
    else:
        delivery = "missing"

    scope = EvidenceScope(tools=scenario.tool_steps > 0, steps=scenario.steps, verifier=not scenario.terminal_error)
    artifact = inspect_record(record, scope=scope)
    checks = artifact["checks"] + inspect_behavior(
        witness,
        record,
        http_errors=scenario.http_errors,
        terminal_error=scenario.terminal_error,
        tool_steps=scenario.tool_steps,
        expected_reward=scenario.expected_reward,
        judge_verifier=scenario.judge_verifier,
        fingerprint=_fingerprint,
    )
    health_inputs = [path for path in [rollouts_path, failures_path] if path.is_file()]
    checks += inspect_health(
        health_inputs,
        output=health_report.parent,
        expectations=scenario.health_expectations,
        steps=scenario.steps,
    )
    if scenario.compaction is not None:
        checks += inspect_compaction(
            witness, record, expected=scenario.compaction, policy_responses=scenario.tool_steps + 1
        )
    summary, report = None, None
    if record is not None:
        destination, summary = inspect_bundle(bundle, output=directory / "evidence", scope=scope)
        report = str(destination.relative_to(directory) / "evidence_summary.json")
    evidence = {}
    for key in scenario.evidence:
        verdict = artifact["evidence"][key]["verdict"]
        evidence[key] = {"verdict": verdict, "artifact_verdict": verdict}
    behavioral = [c for c in checks if c["kind"] == "behavioral"]
    behavior_passed = all(c["status"] in ("pass", "not_applicable") for c in behavioral)
    p0_passed = gate_passes(checks)
    passed = p0_passed and (scenario.tier == "P0" or gate_passes(checks, tier=scenario.tier))
    return {
        "scenario": scenario.name,
        "tier": scenario.tier,
        "exercised": record is not None,
        "verdict": "fulfilled" if passed else "not_fulfilled",
        "p0_verdict": "fulfilled" if p0_passed else "not_fulfilled",
        "issues": [reason for c in checks if c["status"] == "fail" for reason in c["reasons"]],
        "checks": checks,
        "behavioral_status": "pass" if behavior_passed else "fail",
        "execution": execution,
        "delivery": delivery,
        "model_attempts": len((witness or {}).get("attempts", [])),
        "evidence": evidence,
        "artifact_report": report,
        "health_report": str(health_report.relative_to(directory)) if health_inputs else None,
        "hashes": {
            path.name: digest_file(path)
            for path in (
                rollouts_path,
                failures_path,
                witness_path,
                directory / "runtime.json",
                directory / "launch.json",
                health_report,
            )
            if path.exists()
        },
    }


def _unsupported_result(scenario: Scenario, reason: str) -> dict:
    """Fail a declared capability requirement without claiming an episode was exercised."""
    checks = Results()
    checks.add("scenario.supported", "behavioral", "fail", tier=scenario.tier, reason=reason)
    return {
        "scenario": scenario.name,
        "tier": scenario.tier,
        "unsupported_reason": reason,
        "exercised": False,
        "verdict": "not_fulfilled",
        "issues": [reason],
        "checks": checks.dump(),
        "execution": {"skipped": True},
        "model_attempts": 0,
        "evidence": {},
        "artifact_report": None,
    }


def _combine_runs(scenario: Scenario, runs: dict[str, dict]) -> dict:
    """One scenario passes only when every prescribed run demonstrates its checks."""
    checks = Results()
    for name, result in runs.items():
        for check in result["checks"]:
            checks.add(
                check["id"],
                check["kind"],
                check["status"],
                tier=check["tier"],
                evidence=tuple(check.get("evidence", ())),
                location=f"{name}: " + "; ".join(check.get("locations", [])),
                reason=f"{name}: " + "; ".join(check["reasons"]) if check.get("reasons") else "",
                blocked_by=check.get("blocked_by", ()),
            )
        if result.get("checker_error"):
            checks.add(
                "scenario.inspection",
                "behavioral",
                "fail",
                tier=scenario.tier,
                reason=f"{name}: could not inspect the run's artifacts",
            )
    evidence = {}
    for key in scenario.evidence:
        verdict = (
            "fulfilled"
            if all(result["evidence"].get(key, {}).get("verdict") == "fulfilled" for result in runs.values())
            else "not_fulfilled"
        )
        evidence[key] = {"verdict": verdict, "artifact_verdict": verdict}
    return {
        "scenario": scenario.name,
        "tier": scenario.tier,
        "exercised": all(result["exercised"] for result in runs.values()),
        "verdict": "fulfilled"
        if all(result["verdict"] == "fulfilled" for result in runs.values())
        else "not_fulfilled",
        "p0_verdict": "fulfilled"
        if all(gate_passes(result["checks"]) for result in runs.values())
        else "not_fulfilled",
        "checks": checks.dump(),
        "issues": [f"{name}: {issue}" for name, result in runs.items() for issue in result.get("issues", [])],
        "evidence": evidence,
        "runs": runs,
    }


def run_suite(
    *,
    harnesses: list[str],
    scenarios: tuple[Scenario, ...],
    output: Path,
    timeout: float,
    gate_tier: PriorityTier = "P0",
) -> tuple[dict, int]:
    """Run each requested harness/scenario in a fresh process and publish the completed report."""
    if not harnesses or not scenarios:
        raise ValueError("at least one harness and one scenario are required")
    if not any(s.tier <= gate_tier for s in scenarios):
        raise ValueError("no selected scenarios are covered by --gate-tier; use --gate-tier P1 for compaction")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = suite_manifest(scenarios)
    manifest.update(
        harnesses=harnesses,
        timeout=timeout,
        python=sys.version,
        runner_sources={p.name: digest_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        checker_sources={
            p.name: digest_file(p) for p in sorted(Path(harness_capabilities.__file__).parent.glob("*.py"))
        },
        health_sources={
            str(p.relative_to(ROOT)): digest_file(p)
            for p in [
                ROOT / "nemo_gym/rollouts/rollout_health.py",
                *sorted((ROOT / "nemo_gym/rollouts/health").glob("*.py")),
            ]
        },
    )
    (output / "suite.json").write_text(_json(manifest))
    rows = {}
    execution_error = False
    for harness in harnesses:
        results = []
        for scenario in scenarios:
            scenario_directory = output / harness / scenario.name
            configured_runs = _settings(harness, scenario_directory, timeout, scenario).get("runs")
            runs = {}
            for run in configured_runs or [None]:
                directory = scenario_directory / run if run is not None else scenario_directory
                directory.mkdir(parents=True)
                print(f"{harness}: {scenario.name}" + (f" ({run})" if run is not None else ""), flush=True)
                if reason := _settings(harness, directory, timeout, scenario, run=run).get("unsupported_reason"):
                    print(f"Declared unsupported (not run): {reason}", flush=True)
                    result = _unsupported_result(scenario, reason)
                    (directory / "scenario_result.json").write_text(_json(result))
                    runs[run] = result
                    continue
                command = [
                    sys.executable,
                    "-m",
                    "scripts.harness_conformance.episode",
                    "--harness",
                    harness,
                    "--scenario",
                    scenario.name,
                    "--directory",
                    str(directory),
                    "--timeout",
                    str(timeout),
                ]
                if run is not None:
                    command += ["--run", run]
                execution = run_process(command, directory=directory, timeout=timeout + 30)
                execution_error |= scenario.tier <= gate_tier and (
                    execution["returncode"] != 0 or execution["timed_out"]
                )
                try:
                    result = inspect_episode(scenario, directory, execution)
                except (ConfigError, OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError) as exc:
                    execution_error |= scenario.tier <= gate_tier
                    result = {
                        "scenario": scenario.name,
                        "tier": scenario.tier,
                        "exercised": False,
                        "verdict": "not_fulfilled",
                        "execution": execution,
                        "checker_error": type(exc).__name__,
                        "checks": [],
                        "issues": ["could not inspect this episode's artifacts"],
                        "artifact_report": None,
                        "evidence": {
                            key: {"verdict": "not_fulfilled", "artifact_verdict": "not_fulfilled"}
                            for key in scenario.evidence
                        },
                    }
                (directory / "scenario_result.json").write_text(_json(result))
                runs[run] = result
            result = _combine_runs(scenario, runs) if configured_runs else runs[None]
            (scenario_directory / "scenario_result.json").write_text(_json(result))
            results.append(result)
        counts = {}
        for key in NAMES:
            required = [r for r in results if key in r["evidence"]]
            counts[key] = {
                "required": len(required),
                "observed": sum(r["exercised"] for r in required),
                "passed": sum(r["evidence"][key]["verdict"] == "fulfilled" for r in required),
            }
        rows[harness] = {
            "scenarios": results,
            "evidence": counts,
            "verdict": "fulfilled"
            if all(r["verdict"] == "fulfilled" for r in results if r["tier"] <= gate_tier)
            else "not_fulfilled",
        }
    passed = all(row["verdict"] == "fulfilled" for row in rows.values())
    summary = {
        "schema_version": "harness-probe-report/v1",
        "suite": SUITE,
        "gate_tier": gate_tier,
        "runner_status": "completed",
        "full_suite": scenarios == SCENARIOS,
        "verdict": "fulfilled" if passed else "not_fulfilled",
        "suite_sha256": digest_file(output / "suite.json"),
        "harnesses": rows,
        "limits": [
            "local harness runtime and controlled Chat/Responses/Messages model only; no remote sandbox qualification",
            "existing general checks stay P0; compaction scenarios and their new checks are P1",
            "compaction trigger support depends on the selected harness runtime and configuration",
            "context before/after measurements are outside this fixture",
            "multimodal, parallelism and deployment health are outside this suite",
        ],
    }
    (output / "conformance_report.md").write_text(render_matrices(rows))
    temporary = output / ".conformance_summary.json.tmp"
    temporary.write_text(_json(summary))
    os.replace(temporary, output / "conformance_summary.json")
    return summary, 2 if execution_error else 0 if passed else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--harness",
        action="append",
        choices=HARNESSES,
        help="repeat for a matrix; defaults to all registered harnesses",
    )
    parser.add_argument(
        "--scenario", action="append", choices=[s.name for s in SCENARIOS], help="run a diagnostic subset"
    )
    parser.add_argument("--output", type=Path, help="new directory for rollouts, captures, witnesses and reports")
    parser.add_argument("--timeout", type=float, default=90, help="seconds per harness episode (default: 90)")
    parser.add_argument(
        "--gate-tier",
        choices=("P0", "P1"),
        default="P0",
        help="fail for scenarios through this priority (default: P0)",
    )
    parser.add_argument("--list-scenarios", action="store_true")
    args = parser.parse_args(argv)
    if args.list_scenarios:
        print(_json(suite_manifest(SCENARIOS)), end="")
        return 0
    if args.output is None:
        parser.error("--output is required")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a finite positive number")
    harnesses = list(dict.fromkeys(args.harness or HARNESSES))
    scenarios = tuple(s for s in SCENARIOS if not args.scenario or s.name in args.scenario)
    try:
        _, code = run_suite(
            harnesses=harnesses,
            scenarios=scenarios,
            output=args.output,
            timeout=args.timeout,
            gate_tier=args.gate_tier,
        )
    except (ConfigError, OSError, ValueError, TypeError, KeyError) as exc:
        print(f"runner_error: {exc}", file=sys.stderr)
        return 2
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(
            "The job summary links the uploaded report and probe logs (probes/conformance_report.md in the artifact)."
        )
    else:
        print(args.output.resolve() / "conformance_report.md")
    return code
