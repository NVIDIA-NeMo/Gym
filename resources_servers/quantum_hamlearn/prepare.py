# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate keyed Gym prompts without storing the private Hamiltonian in any row."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

from resources_servers.quantum_hamlearn.lab import Lab, deployment_key, public_sha256


PROMPT = """Identify a 10-qubit Hamiltonian H = 1/2 sum_P omega[P] P. Terms are Pauli strings in known local
axes, e.g. X0Y1. You have two tools, probe and submit. Complete the experiment by calling submit.
The device lists ALL possible terms. The old notebook is unreliable, including signs and zeros.
Coefficients are in [-0.65, 0.65] rad/us, some are zero. Unreported terms are scored as zero.
Probe a list of term names at one time, with the requested shots PER TERM. Ideal echo isolates each
term. The number of +1 results for each term is binomial with p=(1+c*sin(omega*time_us))/2,
where c=visibility*exp(-time_us/T2_us). In the unambiguous range |omega*time_us| < pi/2, estimate
omega = asin(clip((2*plus_counts/shots-1)/c, -1, 1))/time_us. Longer times can be ambiguous.
Choose 16 to 4096 shots per term and 0.05 to 6.0 us in steps of 0.05. A batch of n terms costs
n*shots total shots and n*shots*time_us total microseconds. Rejected batches cost nothing.
You can measure all 19 terms in one tool call if both budgets permit. Refine as needed.
Call submit once with a nonempty estimates object mapping measured term names to numbers.
Every estimate must be in [-0.75,0.75]. Aim for max absolute error <= 0.085 and relative L2 error <= 0.12.
The reward improves continuously as the worse of these two normalized errors decreases."""

TOOLS = [
    {
        "type": "function",
        "name": "probe",
        "strict": False,
        "description": "Measure distinct terms by echo. Returns the count of +1 shots for each and remaining budgets.",
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["terms", "time_us", "shots"],
            "properties": {
                "terms": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 19},
                "time_us": {"type": "number", "minimum": 0.05, "maximum": 6.0},
                "shots": {"type": "integer", "minimum": 16, "maximum": 4096},
            },
        },
    },
    {
        "type": "function",
        "name": "submit",
        "strict": False,
        "description": "Finish by submitting a map of measured term names to coefficient estimates in rad/us.",
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["estimates"],
            "properties": {"estimates": {"type": "object", "additionalProperties": {"type": "number"}}},
        },
    },
]


def row(*, split: str, instance_id: str, key: bytes) -> dict:
    if instance_id.startswith("design-full-"):
        from resources_servers.quantum_hamlearn.reference.full import TIMES, FullLab

        public = FullLab(split=split, instance_id=instance_id.removeprefix("design-"), key=key).public()
        prompt = (
            "Choose one evolution time for a balanced experiment identifying 111 Hamiltonian coefficients "
            "on ten qubits. Call run_design once. A fixed numerical solver fits and submits the estimates. "
            "Short times amplify shot noise after division by time. Long times amplify nonlinear bias even "
            "after local corrections. The maximum coefficient magnitude is 0.60 rad/us. "
            "All 360 probes use the same duration. The goal is max absolute error <= 0.085 and relative L2 <= 0.12."
        )
        tools = [
            {
                "name": "run_design",
                "type": "function",
                "strict": False,
                "description": "Acquire all 360 probes and finish with the fitted coefficients.",
                "parameters": {
                    "type": "object",
                    "required": ["time_us"],
                    "additionalProperties": False,
                    "properties": {"time_us": {"type": "number", "enum": list(TIMES)}},
                },
            }
        ]
    elif instance_id.startswith("full-"):
        from resources_servers.quantum_hamlearn.reference.full import FullLab

        public = FullLab(split=split, instance_id=instance_id, key=key).public()
        prompt = "Identify this ten-qubit Hamiltonian. Use the device procedure and finish with the submit tool."
        tools = deepcopy(TOOLS)
        tools[0]["description"] = "Measure the given groups of 36 balanced probes. Returns counts in procedure order."
        fields = tools[0]["parameters"]["properties"]
        fields["terms"] = {
            "type": "array",
            "items": {"type": "string", "enum": public["groups"]},
            "minItems": 1,
            "maxItems": 10,
        }
        fields["time_us"]["maximum"] = 2.5
        fields["shots"] = {"type": "integer", "enum": [public["shots_per_row"]]}
        tools[1]["description"] = "After probing all ten groups, submit a map from Pauli term names to coefficients."
    else:
        public = Lab(split=split, instance_id=instance_id, key=key).public()
        prompt, tools = PROMPT, TOOLS
    visible = public
    if instance_id.startswith("design-full-"):
        visible = {k: public[k] for k in ("shots_per_row", "time_budget_us", "max_probe_rows")}
    return {
        "split": split,
        "instance_id": instance_id,
        "public_sha256": public_sha256(public),
        "responses_create_params": {
            "input": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": "Characterize this device.\n" + json.dumps(visible)},
            ],
            "tools": tools,
            "parallel_tool_calls": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=1024)
    parser.add_argument("--eval", type=int, default=128)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--release", action="store_true", help="Materialize the five published evaluation tasks")
    modes.add_argument("--full", action="store_true", help="Create separate full-train and full-eval Qsim rows")
    modes.add_argument("--design", action="store_true", help="Choose probe time with a fixed measurement fitter")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()
    if min(args.train, args.eval) < 1:
        parser.error("Both splits need at least one instance")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.release:
        from resources_servers.quantum_hamlearn.release import release_rows

        rows = release_rows()
        with (args.output / "example.jsonl").open("w", encoding="utf-8") as stream:
            for item in rows:
                print(json.dumps(item, ensure_ascii=False, separators=(",", ":")), file=stream)
        return
    key = deployment_key()
    prefix = "design-full-" if args.design else "full-" if args.full else ""
    for dataset, split, count in (
        ("train", "train", args.train),
        ("eval", "eval", args.eval),
        ("example", "train", 5),
    ):
        name = "analytic-example" if not prefix and dataset == "example" else prefix + dataset
        with (args.output / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for i in range(count):
                item = row(split=split, instance_id=f"{name}-{i:06d}", key=key)
                print(json.dumps(item, separators=(",", ":")), file=stream)


if __name__ == "__main__":
    main()
