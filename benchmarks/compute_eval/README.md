# ComputeEval

Prepares [ComputeEval](https://github.com/NVIDIA/compute-eval) for Gym's `harbor` environment server: compute-eval's
exporter writes one Harbor task folder per problem into `environments/harbor/compute_eval/`, where the dataset entry
lives. See that folder's README for the task shape and how to run it.

## Measurement contract

- **Source:** `nvidia/compute-eval` on Hugging Face, release `2026-2` (591 problems) by default; `--release` picks
  another, such as `2026-3`. Loaded and exported by `nvidia-compute-eval` at the version pinned in `pyproject.toml`.
  The problems are downloaded at a pinned revision of the dataset (`DATASET_REVISION`, `aa0a36ec`), so a later
  dataset release changes nothing here.
- **Selection:** a release's default selection, the set its scores are reported on: every problem for `2026-2`,
  139 problems in 12 groups for `2026-3`. `--all-groups` exports every problem of the release (705 for `2026-3`).
  Each `task.toml` records the release and the selection.
- **License:** NVIDIA Evaluation Dataset License Agreement (evaluation only), so the dataset is a benchmark and
  never enters a training split.
- **Task:** the agent edits `/workspace`, which starts with the problem's context files; `instruction.md` holds the
  prompt and the build command. The hidden tests and the baseline solution never enter the agent's sandbox.
- **Scoring:** reward 1 if compute-eval's grader passes the solution (source references, build, hidden tests),
  else 0, graded in a separate GPU sandbox. Higher is better. For problems with a benchmark command the grader
  also reports `speedup` over the baseline solution as an extra number per task. In `2026-2` it does not change the
  reward. In `2026-3`, 114 problems set a required speedup, and a solution must also reach it to get reward 1.
- **Not scored:** a rollout whose verifier sandbox has no usable GPU, or whose problem the grader skips there, is
  masked (`verify.py` exits 75 with no reward). It is not a 0.
- **Run conditions:** agent timeout 1800 s; verifier timeout 60 s plus twice the problem's timeout, and for a timed
  problem also the baseline's build and test and both benchmark runs; 4 CPUs, 8 GiB memory, 20 GiB storage and one
  GPU per sandbox.

## Pinned versions

Three pins must move together:

| Pin | Where |
|---|---|
| compute-eval (exporter) | `pyproject.toml` and `uv.lock` |
| Grader image | `--image` of `prepare.py`; it ends up in every `task.toml` |
| Hugging Face dataset revision | `DATASET_REVISION` in `prepare.py` |

To move to a new compute-eval release:

1. Set that release in `dependencies`.
2. Run `uv lock --project benchmarks/compute_eval`.
3. Set `DATASET_REVISION` to a dataset revision that holds the releases you run. Older releases stay available
   at a newer revision, under `data/archive/`.
4. Build the grader image of the same release (see `environments/harbor/compute_eval/README.md`), and re-run
   `prepare.py` with it.
