# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Static checks of the Nucleo agent image's Dockerfile: what it pins, what it prunes, and where it agrees with the task.

The image is too large to build in a unit test, so these read the Dockerfile. They guard the properties a build error
would hide: the commit pin, that nothing carrying a reference structure survives in a layer, and that the paths the
instruction names exist.
"""

import re
import tomllib
from pathlib import Path

import pytest

from benchmarks.nucleo_prepare.prepare_tasks import PINNED_COMMIT
from tests.unit_tests.benchmarks.nucleo_dockerfile import env_values, parse_dockerfile, run_containing, runs


NUCLEO_DIR = Path(__file__).resolve().parents[3] / "environments" / "nucleo"
DOCKERFILE = NUCLEO_DIR / "environment" / "Dockerfile"

# What upstream's blind-run rule keeps the agent from opening (agentic/benchmark/harness/prompt_template.md, rule 3),
# as the paths the checkout holds: the references, the evaluation records, and the ground truth of the tutorial targets.
PRUNED = (
    "benchmark/data",
    "evals",
    "casp17",
    "agentic/benchmark/results",
    "agentic/benchmark/effort_study",
    "tutorial/examples/*/groundtruth.cif",
)


@pytest.fixture(scope="module")
def instructions() -> list[tuple[str, str]]:
    return parse_dockerfile(DOCKERFILE)


def test_base_image_is_the_cuda_toolkit_the_nucleo_environment_is_built_for(instructions):
    (base,) = [argument for keyword, argument in instructions if keyword == "FROM"]
    # CUDA 12.8 matches the torch 2.7.1 cu128 wheels of environment.yml; devel brings the nvcc that the layer-norm
    # kernel's fallback build needs on a GPU the prebuilt kernel does not cover.
    assert re.fullmatch(r"nvidia/cuda:12\.8\.\d+-devel-ubuntu22\.04", base), base


def test_commit_pin_matches_the_task_table_and_is_not_repeated(instructions):
    args = {m.group(1): m.group(2) for _, a in instructions for m in [re.match(r"(\w+)=(\S+)", a)] if m}
    assert args["NUCLEO_COMMIT"] == PINNED_COMMIT
    labels = " ".join(argument for keyword, argument in instructions if keyword == "LABEL")
    assert PINNED_COMMIT not in labels and "${NUCLEO_COMMIT}" in labels


def test_the_build_context_holds_one_script_of_ours_and_nothing_else_comes_from_it(instructions):
    # Everything else comes from pinned public sources (Nucleo's commit, Hugging Face), each checked at build time.
    taken = [argument for keyword, argument in instructions if keyword in ("COPY", "ADD")]
    assert taken == ["strip_eval_templates.py /tmp/strip_eval_templates.py"]
    # What the build context holds is what the image can take from it: the Dockerfile and that script.
    context = {path.name for path in (NUCLEO_DIR / "environment").iterdir() if path.name != "__pycache__"}
    assert context == {"Dockerfile", "strip_eval_templates.py"}


def test_template_slots_that_are_an_answer_are_blanked_after_staging_and_the_build_fails_if_one_is_left(instructions):
    position = {keyword + " " + argument.split()[0]: index for index, (keyword, argument) in enumerate(instructions)}
    staging = instructions.index(("RUN", run_containing(instructions, "scripts/fetch_eval_data.sh")))
    stripping = instructions.index(("RUN", run_containing(instructions, "python /tmp/strip_eval_templates.py")))
    dot_env = instructions.index(("RUN", run_containing(instructions, "> .env")))
    copy = position["COPY strip_eval_templates.py"]
    # The inputs are staged and checked against the paper's first; the agent's `.env` is written last.
    assert staging < copy < stripping < dot_env
    run = instructions[stripping][1]
    assert run.startswith('python /tmp/strip_eval_templates.py "${NUCLEO_AGENTIC_INPUTS}"')
    # Nothing may turn its failure into success, and the script does not stay behind.
    assert "||" not in run and ";" not in run
    assert run.endswith("&& rm /tmp/strip_eval_templates.py")


def test_no_entrypoint_or_command_stands_in_the_way_of_the_sandbox_keep_alive(instructions):
    assert not [keyword for keyword, _ in instructions if keyword in ("ENTRYPOINT", "CMD", "USER")]


def test_checkout_is_pinned_verified_and_pruned_in_the_layer_that_fetches_it(instructions):
    run = run_containing(instructions, "git fetch")
    assert 'git fetch -q --depth 1 origin "${NUCLEO_COMMIT}"' in run
    assert 'test "$(git rev-parse HEAD)" = "${NUCLEO_COMMIT}"' in run
    removal = run.split("rm -rf", 1)[1].split("&&", 1)[0]
    for path in PRUNED:
        assert path in removal, f"{path} is not removed in the layer that fetches the checkout"
    # A shallow clone keeps every blob: with .git left, `git checkout` would restore the deleted references.
    assert re.search(r"(^|\s)\.git(\s|$)", removal)
    # The commit stays recorded for the run's provenance.
    assert "> NUCLEO_COMMIT" in run
    # No later layer brings anything back through git.
    later = runs(instructions)[runs(instructions).index(run) + 1 :]
    assert not [r for r in later if re.search(r"\bgit\s+(clone|fetch|checkout|restore|pull|reset|init)\b", r)]


def test_evaluation_inputs_are_fetched_staged_and_deleted_in_one_layer(instructions):
    run = run_containing(instructions, "scripts/fetch_eval_data.sh")
    # The evaluation inputs hold the targets' bioassembly pkls, which are reference structures: deleted in the same
    # layer, after staging, so they never exist in an image layer the agent's filesystem is built from.
    for step in ("stage_public.py", "! -name ccd_cache -exec rm -rf {} +"):
        assert step in run, f"{step!r} is not in the layer that fetches the evaluation inputs"
    assert run.index("fetch_eval_data.sh") < run.index("stage_public.py") < run.index("rm -rf")
    assert "--no-verify" not in run


def test_weights_and_the_component_dictionary_are_checked_against_the_release_sums(instructions):
    run = run_containing(instructions, "scripts/fetch_weights.sh")
    assert "--no-verify" not in run and "--no-kernel" not in run and "--no-ccd" not in run


def test_installs_the_three_environments_and_not_the_blackwell_one(instructions):
    text = " ".join(runs(instructions))
    for environment_file in ("environment.yml", "benchmark/env/nucleo_ost.yml", "scripts/relax_qc/nucleo_openmm.yml"):
        assert f"mamba env create -y -f {environment_file}" in text
    assert "environment-bw.yml" not in text
    assert "pip install --no-cache-dir --no-deps -e ." in text


def test_default_tools_are_the_ones_the_workflow_looks_for(instructions):
    env = env_values(instructions)
    assert env["PATH"].startswith("/opt/conda/envs/nucleo/bin:/opt/conda/bin:")
    assert env["NUCLEO_USALIGN"] == "/opt/conda/envs/nucleo/bin/USalign"
    assert env["NUCLEO_OST"] == "/opt/conda/envs/nucleo_ost/bin/ost"
    assert (env["NUCLEO_INFER_ENV"], env["NUCLEO_OST_ENV"], env["NUCLEO_OPENMM_ENV"]) == (
        "nucleo",
        "nucleo_ost",
        "nucleo_openmm",
    )


def test_dot_env_carries_every_nucleo_variable_the_image_sets(instructions):
    env = env_values(instructions)
    run = run_containing(instructions, "> .env")
    in_dot_env = set(re.search(r"NUCLEO_\(([^)]*)\)", run).group(1).split("|"))
    assert in_dot_env == {name.removeprefix("NUCLEO_") for name in env if name.startswith("NUCLEO_")}


def test_paths_agree_with_the_instruction_and_task_toml(instructions):
    env = env_values(instructions)
    instruction = (NUCLEO_DIR / "instruction.template.md").read_text()
    assert env["NUCLEO_ROOT_DIR"] == "/opt/nucleo" and "`/opt/nucleo`" in instruction
    assert f"{env['NUCLEO_AGENTIC_INPUTS']}/{{{{ target }}}}/input.json" in instruction
    workdirs = [argument for keyword, argument in instructions if keyword == "WORKDIR"]
    assert workdirs[-1] == tomllib.loads((NUCLEO_DIR / "task.toml").read_text())["environment"]["workdir"]
    # The run directory the instruction fixes sits under the sandbox's working directory.
    assert "Output directory (out_dir, $RUN): /workspace/run" in instruction
