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
"""Check that a change to config composition leaves every shipped config resolving as before.

Resolve each shipped config with two checkouts of Gym and compare what they produce:

    cd <base checkout>   && PYTHONPATH=. python <this file> dump /tmp/base.json
    cd <branch checkout> && PYTHONPATH=. python <this file> dump /tmp/branch.json
    python <this file> diff /tmp/base.json /tmp/branch.json

`dump` resolves every YAML file under the folders that ship configs, once on its own and once with a model
config, the way `gym env resolve --config <file> [--model-type vllm_model]` does, with no other flag. It records
the resolved config, or the error class and message when the file does not resolve. `diff` exits non-zero and
lists every config whose record differs. Run both dumps with the same interpreter and environment variables.

`dump --agent-type-config <agent config> [--only benchmarks/]` repeats the comparison for a run that selects an
agent with `--agent-type`, to check a selection that is meant to compose as before.
"""

import argparse
import contextlib
import io
import json
import logging
import re
import sys
import warnings
from pathlib import Path


# Folders whose YAML files are configs a user loads, relative to the checkout.
CONFIG_GLOBS = (
    "benchmarks/**/*.yaml",
    "environments/**/*.yaml",
    "environment_servers/*/configs/**/*.yaml",
    "resources_servers/*/configs/**/*.yaml",
    "responses_api_agents/*/configs/**/*.yaml",
    "responses_api_models/*/configs/**/*.yaml",
)
MODEL_CONFIG = "responses_api_models/vllm_model/configs/vllm_model.yaml"
# Values a run supplies from env.yaml or the command line; fixed here so both checkouts see the same.
RUN_VALUES = {
    "policy_base_url": "http://policy.invalid/v1",
    "policy_api_key": "unused",
    "policy_model_name": "policy-model",
}
# Each parse picks free ports, so they differ between any two runs.
_PORT = re.compile(r"^\d{4,5}$")


def config_paths(root: Path) -> list[str]:
    """Every shipped config file under `root`, as sorted paths relative to it."""
    return sorted({path.relative_to(root).as_posix() for glob in CONFIG_GLOBS for path in root.glob(glob)})


def normalize(node: object, root: str) -> object:
    """Drop what differs between two resolutions of one config by one checkout: ports and the checkout's path."""
    if isinstance(node, dict):
        return {
            key: "<port>" if key == "port" and _PORT.match(str(value)) else normalize(value, root)
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [normalize(value, root) for value in node]
    if isinstance(node, str):
        return node.replace(root, "<root>")
    return node


def resolve(paths: list[str], root: Path, *, agent_type_config: str | None = None) -> dict[str, object]:
    """Resolve the listed config files together and return the resolved config, or the error that stopped it.

    `agent_type_config` is the config `--agent-type` would load, selected the way that flag selects it.
    """
    from omegaconf import OmegaConf

    from nemo_gym.config import GlobalConfigDictParser, GlobalConfigDictParserConfig

    sys.argv = ["gym", f"+config_paths=[{','.join(paths)}]"]
    if agent_type_config is not None:
        sys.argv = ["gym", f"+config_paths=[{','.join([*paths, agent_type_config])}]"]
        sys.argv.append(f"+_selected_agent_config={agent_type_config}")
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            resolved = GlobalConfigDictParser().parse(
                GlobalConfigDictParserConfig(
                    initial_global_config_dict=OmegaConf.create(RUN_VALUES), skip_load_from_dotenv=True, offline=True
                )
            )
        container = OmegaConf.to_container(resolved, resolve=False, throw_on_missing=False)
        return {"resolved": normalize(container, str(root))}
    # The record is the error itself: a config that fails must fail the same way in both checkouts.
    except BaseException as error:  # noqa: BLE001
        if isinstance(error, KeyboardInterrupt):
            raise
        return {"error": type(error).__name__, "message": normalize(str(error), str(root))}


def dump(out: Path, *, only: str | None = None, agent_type_config: str | None = None) -> None:
    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)
    root = Path.cwd().resolve()
    records = {}
    for path in config_paths(root):
        if only is not None and not path.startswith(only):
            continue
        records[path] = resolve([path], root, agent_type_config=agent_type_config)
        records[f"{path} + model"] = resolve([path, MODEL_CONFIG], root, agent_type_config=agent_type_config)
    out.write_text(json.dumps(records, indent=1, sort_keys=True, default=str))
    resolved = sum("resolved" in record for record in records.values())
    print(f"{len(records)} resolutions of {len(records) // 2} config files; {resolved} resolve")


def differences(base: dict[str, dict], branch: dict[str, dict]) -> dict[str, str]:
    """Map each config whose record differs to a one-line description of how."""
    found = {}
    for name in sorted(base.keys() | branch.keys()):
        before, after = base.get(name), branch.get(name)
        if before == after:
            continue
        if before is None or after is None:
            found[name] = "only in the base dump" if after is None else "only in the branch dump"
        elif "resolved" in before and "resolved" in after:
            found[name] = "resolves to a different config"
        elif "resolved" in before:
            found[name] = f"resolved before, now {after['error']}: {after['message'].splitlines()[0]}"
        elif "resolved" in after:
            found[name] = f"failed before with {before['error']}, now resolves"
        else:
            found[name] = f"fails differently: {before['error']} before, {after['error']} now"
    return found


def diff(base_path: Path, branch_path: Path) -> int:
    base, branch = json.loads(base_path.read_text()), json.loads(branch_path.read_text())
    found = differences(base, branch)
    names = base.keys() | branch.keys()
    if not names:
        print("Both dumps are empty: nothing was compared. Run `dump` from each checkout's root.")
        return 1
    resolved = sum("resolved" in base.get(name, {}) for name in names)
    print(f"{len(names) - len(found)} of {len(names)} resolutions identical ({resolved} resolve in the base dump)")
    for name, how in found.items():
        print(f"  - {name}: {how}")
    return 1 if found else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    dumper = commands.add_parser("dump", help="Resolve every shipped config of the checkout in the current folder.")
    dumper.add_argument("out", type=Path)
    dumper.add_argument("--only", metavar="PREFIX", help="Resolve only the configs whose path starts with PREFIX.")
    dumper.add_argument(
        "--agent-type-config",
        metavar="PATH",
        help="Also select this agent config in every resolution, as `--agent-type` does.",
    )
    compare = commands.add_parser("diff", help="Compare two dumps; exit 1 when any config's record differs.")
    compare.add_argument("base", type=Path)
    compare.add_argument("branch", type=Path)
    args = parser.parse_args()
    if args.command == "dump":
        dump(args.out, only=args.only, agent_type_config=args.agent_type_config)
        return 0
    return diff(args.base, args.branch)


if __name__ == "__main__":
    sys.exit(main())
