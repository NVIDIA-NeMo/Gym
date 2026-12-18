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
"""Capture the tool catalog that ``benchmarks/toolathlon_verified/prepare.py`` builds rows from.

Starts one task container, copies the Toolathlon checkout into it and lists the tools of every MCP server
and local tool the checkout configures, as the model sees them. Run it where the benchmark will run, with the
account set it will use: a server that cannot connect there is recorded as an error and its tasks are left
out of the prepared rows.

    python resources_servers/toolathlon_verified/export_tool_catalog.py \\
        --account-set /path/to/account-set --image /path/to/toolathlon-task-image.sqsh \\
        --sandbox-config nemo_gym/sandbox/providers/enroot/configs/enroot.yaml
"""

import argparse
import asyncio
import json
import shutil
from pathlib import Path

from omegaconf import OmegaConf

from nemo_gym.sandbox import AsyncSandbox, create_provider, resolve_provider_config
from resources_servers.toolathlon_verified.checkout import ToolathlonCheckout
from resources_servers.toolathlon_verified.sandbox import TaskSandbox, new_scratch_dir, task_sandbox_spec


DEFAULT_OUTPUT = Path(__file__).parents[2] / "benchmarks" / "toolathlon_verified" / "data" / "tool_catalog.json"


async def export(args: argparse.Namespace) -> None:
    checkout = ToolathlonCheckout(
        args.checkout,
        account_set=args.account_set,
        github_mcp_server=args.github_mcp_server,
        require_pinned_commit=not args.allow_other_commit,
    )
    named = OmegaConf.to_container(OmegaConf.load(args.sandbox_config), resolve=True)
    provider_config = resolve_provider_config(args.sandbox_provider, named)
    scratch = new_scratch_dir()
    sandbox = AsyncSandbox(create_provider(provider_config))
    # Any task folder satisfies the copy step; its preprocess never runs, so no account is touched.
    task = checkout.task_names()[0]
    box = TaskSandbox(sandbox=sandbox, task=task, scratch=scratch)
    try:
        project = await asyncio.to_thread(checkout.pack_project, scratch / "project.tar")
        task_archive = await asyncio.to_thread(checkout.pack_task, task, scratch / "task.tar")
        await sandbox.start(task_sandbox_spec(image=args.image, ttl_s=args.timeout_s + 1200, ready_timeout_s=600))
        await box.copy_checkout(project, task_archive, timeout_s=600)
        catalog = await box.list_server_tools(timeout_s=args.timeout_s)
    finally:
        await sandbox.stop()
        shutil.rmtree(scratch, ignore_errors=True)
    catalog["checkout_commit"] = checkout.commit
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(catalog, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    served = {name: len(tools) for name, tools in catalog["servers"].items()}
    print(f"wrote {args.output}: {sum(served.values())} tools of {len(served)} MCP servers")
    for name, error in sorted(catalog["errors"].items()):
        print(f"not served: {name}: {error}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--account-set", help="The folder of the account set. Default: the checkout's configs/.")
    parser.add_argument("--checkout", help="Your own Toolathlon checkout. Default: a clone of the pinned commit.")
    parser.add_argument("--github-mcp-server", help="A GitHub MCP server binary for this host's architecture.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--sandbox-config", required=True, help="A Gym sandbox provider config file.")
    parser.add_argument("--sandbox-provider", default="sandbox", help="The provider block's name in that file.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--timeout-s", type=float, default=3600)
    parser.add_argument("--allow-other-commit", action="store_true")
    asyncio.run(export(parser.parse_args()))


if __name__ == "__main__":
    main()
