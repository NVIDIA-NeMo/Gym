# NVIDIA first-party qualification extension; first committed with this Gym integration.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Reuse v5 task-agnostic authentication setup without creating goal outcomes."""

import json
import uuid


def install(case, source, checkpoint):
    from saas_bench import loader

    original = loader.build_prompt

    def build(task, port_map=None, hostname="localhost", tasks_root=None, *, slot):
        from saas_bench.sdg.agent_exploration import _bootstrap_access
        from saas_bench.sdg.benchmark_login_smoke import credentials_from_descriptions

        logins = []
        records = []
        checkpoint("authentication_setup")
        for app in task["meta"]["meta_data"]["sites"]:
            credentials = credentials_from_descriptions(app=app, tasks_root=source / "access_tasks")
            alternate = None
            access = None
            if app not in ["watcharr", "mattermost"]:
                alternate, access = _bootstrap_access(
                    app=app,
                    app_url=f"http://{hostname}:{port_map[app]}",
                    slot=slot,
                    nonce=uuid.uuid4().hex[:16],
                    repair_seed_access=True,
                    credentials=credentials,
                )
            if alternate is not None:
                credentials = alternate
            records.append(
                {
                    "app": app,
                    "access": access,
                    "credentials_available": bool(credentials),
                    "task_outcomes_created": False,
                }
            )
            for credential in credentials:
                value = (
                    "accessAuthCode=" + credential.access_code
                    if credential.kind == "access_code"
                    else ((credential.username + " / ") if credential.username else "") + (credential.password or "")
                )
                logins.append("- " + app + ": " + value)
        (case / "authentication_setup.json").write_text(json.dumps(records, indent=2))
        updated = {
            **task,
            "description_md": task["description_md"] + "\n\n**Login Credentials:**\n" + "\n".join(logins) + "\n",
        }
        checkpoint("mixed_actor")
        return original(updated, port_map, hostname, tasks_root)

    loader.build_prompt = build
