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
from argparse import ArgumentParser
from collections import Counter
from contextlib import nullcontext
from os import stat

import orjson
from tqdm.auto import tqdm


parser = ArgumentParser()
parser.add_argument("--fpath", type=str, required=True)
parser.add_argument("--group-to-write-out", type=str, default=None)
args = parser.parse_args()


f_out_path = "temp.jsonl"
num_wrote_out = 0
failed_counts = Counter()
success_counts = Counter()
with open(args.fpath, "rb") as f, open(f_out_path, "wb") if args.group_to_write_out else nullcontext() as f_out:
    for i, line in tqdm(enumerate(f)):
        row = orjson.loads(line)

        count = 0
        stuck_count = 0
        technical_difficulties_count = 0
        for output_item in row["response"]["output"]:
            if output_item.get("role") == "user":
                content = output_item["content"]
                count += "No valid JSON found in response" in content
            elif output_item.get("type") == "reasoning":
                content = output_item["summary"][0]["text"]
                stuck_count += "stuck" in content or "unresponsive" in content
            elif output_item.get("type") == "message":
                if isinstance(output_item["content"], str):
                    content = output_item["content"]
                elif isinstance(output_item["content"], list):
                    content = output_item["content"][0]["text"]
                else:
                    raise NotImplementedError

                technical_difficulties_count += "Technical difficulties" in content

        is_errored = bool(row["error"])
        is_timeout = is_errored and "raise TimeoutError from exc_val" in row["error"]

        count_dict = {
            "Long model calls": row["model_calls_gt_10min"] >= 6,
            "Model claims to be stuck": stuck_count > 10,
            "No valid JSON found in response": count > 10,
            "Technical difficulties": technical_difficulties_count > 0,
            "Errored (excluding timeout)": is_errored - is_timeout,
            "Timed out": is_timeout,
            "Total samples with reward=0": 1,
        }
        count_dict["Samples covered by the above errors"] = (
            count_dict["Long model calls"] or count_dict["Model claims to be stuck"] or count_dict["Long model calls"]
        )

        if row["reward"]:
            success_counts.update(count_dict)
        else:
            failed_counts.update(count_dict)

        if row["reward"] != 0.0:
            continue

        if args.group_to_write_out and count_dict[args.group_to_write_out]:
            num_wrote_out += 1
            row = row | count_dict
            f_out.write(orjson.dumps(row) + b"\n")


def print_counts(counts: Counter):
    print_str = ""
    for k, v in counts.items():
        print_str += f"{k}: {v} ({int(100 * v / counts['Total samples with reward=0'])}%)\n"
    print(print_str)


print("Successful samples:")
print_counts(success_counts)
print("\nFailed samples:")
print_counts(failed_counts)

if args.group_to_write_out:
    print(
        f"Wrote out {num_wrote_out} rows ({stat(f_out_path).st_size / 1024**2} MB) for `{args.group_to_write_out}` to {f_out_path}"
    )
