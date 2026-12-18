# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/session.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/session.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Isolated OpenCode 2.1.1 sessions for exploration and model-independent execution."""

import copy
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import uuid
from pathlib import Path

from .benchmark_observations import CONTRACT as BENCHMARK_OBSERVATIONS
from .benchmark_observations import selected as benchmark_observations
from .common import diagnostic, read, require, write
from .harness_policy import gym_runtime_config, require_direct_orchestration, validate_gym_context
from .models import redact
from .native_evidence import export, final_output
from .native_transport import OpenCodeModelBridge
from .object_journal import LOGGING_VERSION, build_journal


def run_session(campaign, assignment, output):
    campaign, output = Path(campaign).resolve(), Path(output).resolve()
    if assignment.get("role") == "executor" and assignment.get("exploration_context") is None:
        require(
            benchmark_observations(assignment),
            "Trajectory generation requires the unchanged benchmark observation contract; prepare a fresh campaign",
        )
    launch_config = read(campaign / "config.json")
    use_gym = launch_config.get("orchestrator") == "nemo_gym"
    if use_gym:
        runtime = gym_runtime_config(launch_config)
    else:
        require_direct_orchestration(launch_config)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    write(output / "assignment.json", assignment)
    from .runtime_health import check as check_runtime_health

    check_runtime_health(campaign, assignment["apps"])
    config = read(campaign / "config.json")
    require(
        config.get("harness") == "opencode" and config.get("harness_version") == "2.1.1",
        "New sessions require an OpenCode campaign",
    )
    snapshot = (campaign / "runtime_snapshot").resolve()
    require(snapshot.is_dir(), "frozen runtime snapshot missing")
    context = assignment.get("exploration_context")
    if context is not None:
        require(
            context.get("prompt_version") == config.get("prompt_version"),
            "assignment prompt differs from frozen campaign",
        )
    scratch = Path(tempfile.mkdtemp(prefix="v5_exploration_guided_", dir="/tmp"))
    previous_termination = signal.getsignal(signal.SIGTERM)

    def terminate(signum, frame):
        raise SystemExit("OpenCode session supervisor cancelled")

    signal.signal(signal.SIGTERM, terminate)
    cmd = (
        [runtime["gym_python"], "-m", "saas_bench.v5_exploration_guided.gym_runtime"]
        if use_gym
        else [config.get("python_executable", sys.executable), "-m", "saas_bench.v5_exploration_guided", "session"]
    ) + ["--campaign", str(campaign), "--assignment", str(output / "assignment.json"), "--output", str(output)]
    try:
        with (output / "worker.out").open("w") as stdout, (output / "worker.err").open("w") as stderr:
            child = subprocess.Popen(
                cmd,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
                cwd=scratch,
                env={**os.environ, "PYTHONPATH": str(snapshot), "SAAS_BENCH_TMP": str(scratch)},
            )
            try:
                child.wait(timeout=config["rollout_timeout_seconds"])
                if child.returncode != 0:
                    error = ValueError("browser session child failed")
                    if (output / "session_error.json").is_file():
                        error.diagnostics = read(output / "session_error.json")
                    raise error
            except BaseException:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass  # Preserve the original failure if the child already exited.
                try:
                    child.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait()
                raise
    finally:
        signal.signal(signal.SIGTERM, previous_termination)
        shutil.rmtree(scratch, ignore_errors=True)
    manifest = read(output / "rollout.json")
    if benchmark_observations(assignment) and manifest.get("status") == "completed":
        from .benchmark_observations import validate_sft_alignment

        validate_sft_alignment(output)
    return manifest


def configure_access_shim(snapshot, scratch):
    """Keep the existing container-only mailbox bootstrap working under Enroot."""
    if os.environ.get("SAAS_NRT_ENROOT", "").lower() not in ["1", "true", "yes"]:
        return None
    directory = Path(scratch) / "access-bin"
    directory.mkdir()
    shim = directory / "docker"
    shim.write_text(
        "#!/bin/sh\nexec "
        + shlex.quote(sys.executable)
        + " "
        + shlex.quote(str(Path(snapshot) / "scripts/nrt/docker_enroot_shim.py"))
        + ' "$@"\n'
    )
    shim.chmod(0o700)
    os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")
    return shim


def build_instruction(files, prompt, assignment):
    """Build actor instructions for either exploration or complete-goal execution."""
    if benchmark_observations(assignment):
        return (
            "Task working files directory: " + str(files) + "\n"
            "Complete every requirement and subtask in the supplied goal using native saas_browser tools. "
            "Use observe for screenshots and accessibility state. Browser observations show the state after "
            "the preceding action and inform your next decision. Open only assigned app roots; follow "
            "internal links through the UI. Use expected_url for multi-app calls. "
            "After errors or compaction inspect fresh observations before acting. Never repeat a successful "
            "action just to recover its screenshot. Use only supplied fixtures and report unavailable "
            "prerequisites honestly. Read back persisted results, then stop.\n\n" + prompt
        )
    return (
        "Task working files directory: "
        + str(files)
        + "\n"
        + "Use native saas_browser tools for all app interactions, and native scoped file/todo tools for notes. "
        "Use CSS/role selectors or guarded coordinates; do not emit browser-use action JSON, indexed clicks or done actions. "
        "Open only the supplied app roots. Follow internal links through UI. Use expected_url for multi-app calls. "
        "Inspect fresh evidence after errors; never replay a successful action merely because its screenshot failed. "
        "Each browser result starts with V5_NATIVE_EVIDENCE: step is the integer native MCP invocation ordinal, "
        "not a model turn or browser-use step. Its before/after observations and images are actual captured UI. "
        "For object reports cite that step and pre_action/post_action timing. Only claim fields actually exposed by those observations. "
        + (
            (
                "Choose one concrete primary operation, perform only required setup, and stop browsing after persisted readback. For exploration, submit the typed object report with saas_browser_submit_object_report, correct any validation feedback, then finish without further app actions. "
                if assignment.get("exploration_context") is not None
                else "Complete every requirement and subtask in the supplied goal, read back the persisted final results, then stop. Do not stop after just the first operation. "
            )
            + "Use only supplied fixtures; report unavailable prerequisites honestly. Copy expected_url exactly from the supplied app roots. Keep the report concise.\n\n"
        )
        + prompt
    )


def assigned_apps(assignment):
    apps = assignment["apps"]
    allowed = [1, 2, 3] if assignment.get("stage") in {"trajectory", "verifier_reference"} else [1, 2]
    require(isinstance(apps, list) and len(apps) in allowed and len(set(apps)) == len(apps), "invalid assigned apps")
    return apps


def session(campaign, assignment, output, config_override=None, gym_context=None):
    import yaml

    from saas_bench.opencode.core import (
        HARNESS_VERSION,
        agent_environment,
        context_overflow_recovered,
        opencode_config,
        parse_events,
    )
    from saas_bench.opencode.protocol import execution_health
    from saas_bench.opencode.worker import claim_slot, stop_process
    from saas_bench.sdg.benchmark_login_smoke import credentials_from_descriptions

    campaign, output = Path(campaign).resolve(), Path(output).resolve()
    config = copy.deepcopy(config_override) if config_override is not None else read(campaign / "config.json")
    if config.get("orchestrator") == "nemo_gym":
        validate_gym_context(config, assignment, output, gym_context)
    else:
        require_direct_orchestration(config)
    require(
        config.get("harness") == "opencode" and config.get("harness_version") == HARNESS_VERSION == "2.1.1",
        "New v5 sessions require a fresh OpenCode 2.1.1 campaign",
    )
    require(assignment["role"] in config["models"], "unknown actor role")
    config["models"]["executor"] = copy.deepcopy(config["models"][assignment["role"]])
    benchmark_mode = benchmark_observations(assignment)
    if benchmark_mode:
        if assignment["stage"] == "verifier_reference":
            require(
                config["models"]["executor"]["model"] == config["models"]["astra"]["model"],
                "verifier reference requires the configured designer",
            )
        # Observation parity is a harness contract, independent of actor model identity.
        # Native tool/vision transport compatibility is validated by the actor preflight.
    apps = assigned_apps(assignment)
    from .backends import selected_backend

    config["backend"] = selected_backend(config, apps)
    snapshot = (campaign / "runtime_snapshot").resolve()
    registry = copy.deepcopy(yaml.safe_load((snapshot / "saas_bench/apps.yaml").read_text())["apps"])
    command = shutil.which(config["opencode_command"]) or config["opencode_command"]
    if "/" in command:
        command = str(Path(command).resolve())
    version = subprocess.check_output([command, "--version"], text=True, timeout=30).strip()
    require(version == config["opencode_version"] == "1.17.11", "OpenCode CLI version mismatch")
    from .runtime_health import check as check_runtime_health
    from .runtime_health import record as record_runtime_health

    check_runtime_health(campaign, apps)
    # Slot modules read these settings at import; each session runs in its own process.
    local_root = Path(tempfile.mkdtemp(prefix="v5oc-session-", dir="/tmp"))
    os.environ.update(
        SAAS_SLOT_PREFIX="v5oc_" + uuid.uuid4().hex[:12],
        SAAS_BENCH_TMP=str(local_root / "tmp"),
        SAAS_ENROOT_STATE_DIR=str(local_root / "enroot-state"),
    )
    if config.get("backend", "enroot") == "enroot":
        configure_access_shim(snapshot, local_root)
    from saas_bench.sdg.agent_exploration import _bootstrap_access
    from saas_bench.slot import SlotManager

    process = None
    startup_stage = "startup"

    # A terminated session must unwind the CLI group and live app stack.
    def terminate(signum, frame):
        raise SystemExit("OpenCode v5 session cancelled")

    signal.signal(signal.SIGTERM, terminate)
    secrets = []
    task_id = assignment["id"]
    workspace = local_root / "workspace"
    workspace.mkdir()
    files = workspace / "files"
    files.mkdir()
    (files / "todo.md").write_text(
        "# Session notes\nRecord observed IDs, completed operations and remaining work here.\n"
    )
    (workspace / ".gitignore").write_text("/*\n!/files/\n")
    subprocess.run(["git", "init", "-q", str(workspace)], check=True)
    with claim_slot(Path(config.get("slot_lock_root", "/tmp/saas-opencode-slots")), 4) as slot_id:
        slot = SlotManager(registry, slot_id)
        with tempfile.TemporaryDirectory(prefix="v5oc-visual-") as refresh:
            try:
                slot.start_apps(apps, hostname="127.0.0.1")
                ports = slot.get_port_map(apps)
                startup_stage = "access_bootstrap"
                urls = {a: "http://127.0.0.1:%d" % ports[a] for a in apps}
                logins = []
                bootstraps = []
                for app in apps:
                    credentials = credentials_from_descriptions(
                        app=app, tasks_root=Path(config["access_repo"]) / "tasks"
                    )
                    skip = assignment.get("skip_access_bootstrap", [])
                    require(
                        isinstance(skip, list) and set(skip) <= set(apps) and set(skip) <= {"watcharr"},
                        "invalid task-owned account creation policy",
                    )
                    preserve = assignment.get("preserve_existing_access", [])
                    require(
                        isinstance(preserve, list)
                        and set(preserve) <= set(apps)
                        and set(preserve) <= {"watcharr", "mattermost"}
                        and not set(preserve) & set(skip),
                        "invalid seed-account preservation policy",
                    )
                    if app in preserve:
                        require(bool(credentials), "missing seeded-account credentials: " + app)
                        alternate = None
                        access = {"kind": "existing_seed_account", "outcome_precreated": False}
                    elif app in skip:
                        credentials = []
                        alternate = None
                        access = {"kind": "account_creation_is_the_browser_task", "outcome_precreated": False}
                    else:
                        alternate, access = _bootstrap_access(
                            app=app,
                            app_url=urls[app],
                            slot=slot,
                            nonce=uuid.uuid4().hex[:16],
                            repair_seed_access=True,
                            credentials=credentials,
                        )
                    if alternate is not None:
                        credentials = alternate
                    if access:
                        bootstraps.append({"app": app, **access})
                    for credential in credentials:
                        secrets.extend(
                            v for v in [credential.username, credential.password, credential.access_code] if v
                        )
                        value = (
                            "accessAuthCode=" + credential.access_code
                            if credential.kind == "access_code"
                            else (credential.username + " / " if credential.username else "")
                            + (credential.password or "")
                        )
                        logins.append("- %s: %s" % (app, value))
                record_runtime_health(campaign, apps)
                startup_stage = None
                prompt = (
                    assignment["prompt"]
                    + "\n\nApplication Access URLs:\n"
                    + "\n".join("- %s: %s" % (a, u) for a, u in urls.items())
                    + "\n\nLogin Credentials:\n"
                    + "\n".join(logins)
                )
                socket = Path(refresh) / "browser.sock"
                from .input_fixtures import assigned_inputs

                inputs = assigned_inputs(config, apps)
                if assignment["id"] in config.get("task_input_files", {}):
                    inputs = config["task_input_files"][assignment["id"]]
                if inputs:
                    prompt += "\n\nSupplied upload fixtures (use inspect_input/upload):\n" + "\n".join(inputs)
                browser = {
                    "viewport": {
                        "width": config.get("viewport_width", 1280) if benchmark_mode else 1280,
                        "height": config.get("viewport_height", 960) if benchmark_mode else 720,
                    },
                    "allowed_origins": list(urls.values()),
                    "input_files": inputs,
                    "files_dir": str(files),
                    "artifacts": str(output / "browser"),
                    "ui_only_navigation": True,
                    "refresh_socket": str(socket),
                    "evidence_root": str(output),
                    "exploration_context": assignment.get("exploration_context"),
                }
                write(output / "browser.json", browser)
                bridge_config = copy.deepcopy(config)
                if benchmark_mode:
                    bridge_config.update(stage=assignment["stage"], observation_contract=BENCHMARK_OBSERVATIONS)
                if gym_context is not None:
                    bridge_config.update(base_url=gym_context["policy_base_url"], api_key_env="SAAS_V5_GYM_LOCAL_KEY")
                    # Only the Gym policy hop consumes the global provider request slots.
                    bridge_config.pop("request_limit_directory", None)
                    bridge_config["models"]["executor"]["style"] = "chat/completions"
                    os.environ["SAAS_V5_GYM_LOCAL_KEY"] = "local-gym-model-route"
                with OpenCodeModelBridge(bridge_config, output / "transport", secrets) as bridge:
                    if assignment.get("exploration_context") is not None:
                        bridge.max_actor_iterations = assignment["max_steps"]
                    oc = opencode_config(
                        endpoint=bridge.base_url,
                        model=config["models"]["executor"]["model"],
                        python=sys.executable,
                        browser_config=output / "browser.json",
                        context_tokens=config["context_tokens"],
                        output_tokens=config["max_tokens"],
                        max_steps=assignment["max_steps"],
                        files_dir=files,
                        input_files=inputs if benchmark_mode else None,
                        mcp_timeout_ms=config["mcp_timeout_ms"],
                        refresh_socket=socket,
                    )
                    oc["provider"]["nemo"]["options"]["apiKey"] = bridge.local_key
                    if not benchmark_mode:
                        oc["mcp"]["saas_browser"]["command"][2] = "saas_bench.v5_exploration_guided.native_browser"
                    oc["compaction"].update(
                        {
                            name: config["compaction_" + name]
                            for name in ["auto", "prune"]
                            if "compaction_" + name in config
                        }
                    )
                    write(
                        output / "opencode_runtime_settings.json",
                        {
                            "advertised_context_tokens": config["context_tokens"],
                            "output_token_budget": config["max_tokens"],
                            "compaction": oc["compaction"],
                            "model": config["models"]["executor"]["model"],
                        },
                    )
                    write(workspace / "opencode.json", oc)
                    instruction = build_instruction(files, prompt, assignment)
                    (output / "prompt.txt").write_text(redact(instruction, secrets))
                    env = agent_environment(workspace, snapshot, config["max_tokens"], refresh_socket=socket)
                    with (
                        (output / "events.jsonl").open("w") as stdout,
                        (output / "opencode.stderr").open("w") as stderr,
                    ):
                        process = subprocess.Popen(
                            [
                                command,
                                "run",
                                "--format",
                                "json",
                                "--title",
                                task_id,
                                "--model",
                                "nemo/" + config["models"]["executor"]["model"],
                                instruction,
                            ],
                            cwd=workspace,
                            env=env,
                            stdin=subprocess.DEVNULL,
                            stdout=stdout,
                            stderr=stderr,
                            start_new_session=True,
                        )
                        timed_out = False
                        try:
                            process.wait(timeout=config["rollout_timeout_seconds"] - 60)
                        except subprocess.TimeoutExpired:
                            timed_out = True
                        finally:
                            stop_process(process)
                raw_events, _ = parse_events((output / "events.jsonl").read_text())
                events = redact(bridge.defer_images(raw_events), secrets)
                canonical_context = redact(assignment.get("exploration_context"), secrets)
                health = execution_health(events, timed_out=timed_out)
                process_ok = process.returncode == 0 or process.returncode == 1 and context_overflow_recovered(events)
                result = {
                    "schema_version": "v5_opencode_session_v1",
                    "harness_version": HARNESS_VERSION,
                    "status": "completed"
                    if process_ok and not timed_out and health["termination"] == "final_response"
                    else "error",
                    "agent_output": final_output(events),
                    "trajectory": events,
                    "native_trajectory": events,
                    "execution_health": health,
                    "timed_out": timed_out,
                    "returncode": process.returncode,
                }
                report_path = output / "submitted_object_report.json"
                if assignment.get("exploration_context") is not None and report_path.exists():
                    # Keep the raw submission private with an explicit lineage hash.
                    raw_report = report_path.read_bytes()
                    private_report = output / "submitted_object_report.private.json"
                    private_report.write_bytes(raw_report)
                    private_report.chmod(0o600)
                    result["object_report"] = redact(read(report_path), secrets)
                    write(report_path, result["object_report"])
                # Raw CLI evidence stays private and unchanged. Judge/SFT artifacts use
                # the same credential redaction on both sides of every provenance join.
                for name in ["object_report_attempts.json", "report_validation.json"]:
                    public_path = output / name
                    if public_path.exists():
                        private_path = public_path.with_suffix(".private.json")
                        private_path.write_bytes(public_path.read_bytes())
                        private_path.chmod(0o600)
                        write(public_path, redact(read(public_path), secrets))
                (output / "events.jsonl").chmod(0o600)
                write(output / "native_events.json", events)
                if benchmark_mode:
                    from .benchmark_observations import capture as capture_benchmark_observations

                    capture_benchmark_observations(output)
                ledger = read(output / "exploration_observations.json")
                for item in ledger["steps"]:
                    for side in ["before", "after"]:
                        obs = item.get(side, {})
                        if isinstance(obs.get("dom_action_surface"), str):
                            obs["dom_action_surface"] = redact(obs["dom_action_surface"], secrets)
                            obs["dom_action_surface_sha256"] = (
                                __import__("hashlib").sha256(obs["dom_action_surface"].encode()).hexdigest()
                            )
                write(output / "exploration_observations.json", redact(ledger, secrets))
                write(output / "actor.json", result)
                sft = export(
                    output,
                    events,
                    read(output / "transport/model_calls.json"),
                    canonical_context,
                    observation_contract=BENCHMARK_OBSERVATIONS if benchmark_mode else None,
                )
                manifest = {
                    "schema_version": "v5_exploration_guided_rollout_opencode_v1",
                    "backend": "opencode",
                    "orchestrator": config.get("orchestrator", "direct"),
                    "gym_rollout_id": gym_context["rollout_id"] if gym_context else None,
                    "gym_source_sha256": gym_context["gym_source_sha256"] if gym_context else None,
                    "harness_version": HARNESS_VERSION,
                    "opencode_version": version,
                    "runtime_backend": config["backend"],
                    "evidence_extension": "v5_opencode_evidence_v2",
                    "fresh_stack": True,
                    "environment_instance_id": uuid.uuid4().hex,
                    "status": result["status"],
                    "assignment_id": task_id,
                    "role": assignment["role"],
                    "model": config["models"]["executor"],
                    "apps": apps,
                    "result_path": "actor.json",
                    "native_events_path": "native_events.json",
                    "raw_native_events_path": "events.jsonl",
                    "privacy_normalization": "structured_values_v3_distinct_tokens",
                    "repair_revision": "v5_failure_repairs_20261027",
                    "raw_native_events_sha256": __import__("hashlib")
                    .sha256((output / "events.jsonl").read_bytes())
                    .hexdigest(),
                    "native_events_image_blobs_externalized": True,
                    "native_actions_path": "native_actions.json",
                    "sft_path": "native_sft.jsonl",
                    "sft_capture": sft,
                    "model_calls_path": "transport/model_calls.json",
                    "app_origins": urls,
                    "runtime_settings_path": "opencode_runtime_settings.json",
                    "citation_unit": "native_tool_call_id",
                    "object_report_citation_unit": "native_mcp_call",
                    "exploration_capture_path": "exploration_observations.json",
                    "benchmark_verifier_executed": False,
                    "access_bootstrap": bootstraps,
                    "execution_health": health,
                }
                if benchmark_mode:
                    manifest.update(
                        observation_contract=BENCHMARK_OBSERVATIONS,
                        actor_visible_audit_evidence=False,
                        evidence_extension="v5_benchmark_observations_v1",
                        stage=assignment["stage"],
                        benchmark_observations_sha256=__import__("hashlib")
                        .sha256((output / "exploration_observations.json").read_bytes())
                        .hexdigest(),
                    )
                if assignment.get("exploration_context") is not None:
                    journal = build_journal(output, result, canonical_context)
                    manifest["raw_submitted_object_report"] = {
                        "path": "submitted_object_report.private.json",
                        "sha256": __import__("hashlib")
                        .sha256((output / "submitted_object_report.private.json").read_bytes())
                        .hexdigest(),
                    }
                    manifest.update(
                        logging_contract_version=LOGGING_VERSION,
                        object_report_submission_required=True,
                        submitted_object_report_path="submitted_object_report.json",
                        exploration_context=canonical_context,
                        object_journal_path="object_journal.json",
                        object_journal_status=journal["status"],
                    )
                write(output / "rollout.json", manifest)
                write(
                    output / "provenance.json",
                    {
                        "harness_version": HARNESS_VERSION,
                        "opencode_version": version,
                        "evidence_extension": "v5_opencode_evidence_v2",
                        "runtime_sha256": read(campaign / "manifest.json")["sha256"],
                        "slot_id": slot_id,
                    },
                )
                return manifest
            except BaseException as exc:
                detail = diagnostic(exc)
                if startup_stage is not None:
                    record_runtime_health(campaign, apps, startup_stage, exc)
                    detail["stage"] = startup_stage
                write(output / "session_error.json", detail)
                raise
            finally:
                stop_process(process)
                try:
                    slot.stop_apps(apps)
                except Exception as cleanup_error:
                    write(output / "cleanup_error.json", diagnostic(cleanup_error))
                # Preserve native session/notes/app-startup diagnostics as one archive.
                # Cache and worktree metadata never accumulate on the shared filesystem.
                partial = output / "session_runtime.tar.gz.partial"
                with tarfile.open(partial, "w:gz", compresslevel=1) as archive:
                    archive.add(local_root, arcname="session")
                partial.replace(output / "session_runtime.tar.gz")
                shutil.rmtree(local_root)
