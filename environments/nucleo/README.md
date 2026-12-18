# Nucleo: Agentic Folding

An agent predicts the structure of one RNA target with [Nucleo](https://github.com/RNA-Structure-AI-HHMI/nucleo)
and ships five models. The verifier scores them against the target's experimental structure with Nucleo's own scorer.
Each of the 32 tasks is one target. The agent follows Nucleo's Agentic Folding workflow (`predict-and-select`):
it researches the target before the template cutoff, curates Nucleo's inputs (MSAs, templates, contacts), runs the
Nucleo CASP fleet on one GPU, filters the predictions, and picks five models with reasons.

Format: Harbor task folders on the `harbor` environment server. There is no resources server: the agent's sandbox
image is its tool surface, and `tests/` is the verifier.

| Brief | Here |
| --- | --- |
| Dataset row | One row of `tasks.jsonl`: an RNA target with its template cutoff and one-line description |
| Agent | Any harness, working in the sandbox from `/opt/nucleo/agentic/skills/predict-and-select/SKILL.md` |
| Tools | Nucleo, installed in the agent image: `fleet_predict.py`, the MSA, template, contact, relaxation and selection scripts, and the staged inputs |
| `verify()` | `tests/test.sh`: best-of-5 TM-score against the reference, with Nucleo's `benchmark/scoring` |

## Source, pin, license

| | |
| --- | --- |
| Source | `https://github.com/RNA-Structure-AI-HHMI/nucleo`, v1.0.4 |
| Pin | commit `c48a9cb3f3f8977841b53160efa7352deb462c3e` (`PINNED_COMMIT` in `benchmarks/nucleo_prepare/prepare_tasks.py`, `NUCLEO_COMMIT` in both Dockerfiles) |
| License | Apache-2.0. Nucleo carries its own notices for the Protenix code it derives from; nothing of Nucleo is copied into this repository, both images fetch it at build time |
| Tasks | 32 of the paper's 60 evaluation targets: the 27 external targets and the 5 internal targets whose reference structures ship. The other 28 cannot be scored, so they are not here |
| Adapted text | `instruction.template.md` adapts `agentic/benchmark/harness/prompt_template.md` of Nucleo (Apache-2.0, Stanford University and Howard Hughes Medical Institute) at the pinned commit |

The bundle selection of `tests/score_bundle.py` follows the behavior of Nucleo's `agentic/benchmark/harness/score.py`
(a specification, not copied code).

## The task

The agent works in `/workspace` on a GPU of compute capability below 10 (A100, H100, H200, L4); `task.toml` asks for
one GPU of type H100, H200 or A100, 8 CPUs, 64 GB of memory and 100 GB of disk. It has 4 hours, which the
instruction tells it. Per target it is given the target label, a one-line description and the cutoff date, plus the
staged inputs the paper's cells ran on (`/opt/nucleo_inputs/<target>/`: the input JSON, MSAs and template
candidates). It ships its bundle under `/workspace/run/bundle`: five models `expert/rank_01.pdb` to `rank_05.pdb`
or, when the workflow ships no expert bundle, the same under `base/`.

The agent image (`environment/Dockerfile`, 39 GB on disk) holds Nucleo, its three conda environments (`nucleo`,
`nucleo_ost`, `nucleo_openmm`), the released weights and the staged inputs. The run is blind: everything that carries
a reference structure (`benchmark/data`, `evals`, `casp17`, the benchmark's results, the tutorial ground truths, the
evaluation data and `.git`) is removed in the layer that fetches it. The verifier's reference structures live only in
the verifier's own image (`tests/Dockerfile`), in a different sandbox.

## Scoring

`tests/score_bundle.py` scores in a fresh sandbox, from the `artifacts` of `task.toml` (`/workspace/run/bundle`).

- **Which models.** The expert bundle (five models) unless the workflow withheld it with `bundle/DO_NOT_SHIP.md`;
  else the base bundle; else none. Unlike Nucleo's own harness there is no fallback to the fleet's prediction, so an
  agent that ships nothing scores 0 (`no_bundle`) and the reward measures the agent.
- **Reward.** The best of the five models' TM-score (`tm` of `benchmark/scoring`: USalign 20241108, C1' atoms,
  on-register, all chains). It is continuous, between 0 and 1, and a benchmark's headline is its mean over tasks; it is
  not a pass or fail.
- **Metrics** (numeric keys of `reward.json`, kept per row): `tm_top1` (the TM-score of `rank_01`), `lddt_best5` and
  `lddt_n` (the best stereochemistry-checked OpenStructure 2.11.1 lDDT of the five, only when all five have one),
  `n_unscorable`, `bundle_expert`, `bundle_base`, `no_bundle` and `expert_withheld`.
- **The reward is written before the lDDT pass starts**, and rewritten after it, so a verifier timeout in the slower
  lDDT pass keeps the reward.
- **Unscorable models.** A model the scorer cannot read or match to the reference scores 0 for that model; the other
  models still count. That is the agent's outcome, never an outage.
- **Masked rollouts (exit 75, `harbor:verifier_unavailable`).** Only what the agent cannot influence: a missing
  setting, a reference that is not the pinned file (its sha256 is checked), a USalign or OpenStructure that is not the
  pinned version, or a reference that does not score 1 against itself.

Per target, the published best-of-5 scores of the Nucleo CASP fleet and of Nucleo post-CASP (from the paper's
`evals/paper_results/per_target.tsv`) are in `task_data` and in the table below. Over these 32 targets their means are
TM 0.547 and 0.601 (fleet and post-CASP) and lDDT 0.720 and 0.748. They are context, not pass marks: a single agent run is
noisy, so judge a harness on repeats (`--num-repeats`), not on one rollout.

## Deviations from Nucleo's own benchmark

- No LSF. A Gym sandbox has one GPU and no scheduler, so the instruction tells the agent to run `fleet_predict.py`
  directly (the workflow needs no `bsub`: LSF is used only by the MSA scripts, the mmseqs template script and the
  motif skill).
- The agent reads the instruction and `SKILL.md` from the image; there is no operator, resume protocol or harness
  script. The 300-prediction cap and the 4-hour budget are stated in the instruction.
- No fleet fallback when the agent ships no bundle (see Scoring).
- Optional tools Nucleo cannot bundle (x3dna-dssr, Phenix, the RibonanzaNet-SS weights) are absent; the workflow's
  documented fallbacks apply and the instruction tells the agent to log what it skipped.
- Only the `nucleo` environment is installed, not `nucleo_bw`: Blackwell GPUs are not supported.
- The scorer runs in a separate sandbox, so the agent never has the references.

## Known limits

- **Blindness is structural against accidental leakage only.** The agent may research on the web before the cutoff,
  as in the paper, and could look up the target's own deposition. The instruction forbids it (RES-01); nothing blocks
  it. Audit trajectories before reporting a number.
- **Content-filter refusals.** A harness whose model refuses the task on a viral target ships nothing and scores 0.
- **The oracle needs network access from the sandbox.** It fetches the reference from the pinned commit, because the
  agent image deliberately holds none.
- **Cost.** Upstream measured about 0.3 to 0.4 GPU-hours (H100-equivalent) and about $2 to $20 of model API per target.

## Status

Checked without a GPU:

- The unit tests (`tests/unit_tests/benchmarks/test_nucleo_*.py`), and both Dockerfiles pass `docker build --check`.
- All 32 rendered tasks load with Gym's loader: the two images resolve from one build context each, every task gets
  its own reference, the verifier is separate, and the digests are distinct.
- The verifier image built for linux/amd64 (under emulation, on an arm64 Mac). In that image, `/tests/test.sh` scored
  the oracle bundle of each of the 32 targets at reward 1.0000, and the negative cases behave as described under
  Scoring: no bundle scores 0 and is not masked, unreadable or wrong-target models score 0 with exit 0, one good model
  among junk keeps its score, and a reference that is not the pinned file exits 75 without a reward file.

Checked on a GPU host (one NVIDIA H100 80 GB, driver 580, Ubuntu 24.04, Docker 29 with the NVIDIA Container Toolkit,
Docker sandbox):

- Both images build from the Dockerfiles: the agent image is 39 GB and the verifier image 3.8 GB.
- `gym dataset validate environments/nucleo --sandbox docker` solves all 32 tasks with reward 1.0 (the verifier takes
  21 to 52 seconds per task). That covers Gym's separate verifier sandbox with the bundle copied across as an
  artifact, the oracle's fetch from GitHub inside the sandbox, and the seven mmCIF conversions.
- The first run over all 32 tasks failed at start-up: the ids `9e74` and `9e75` were read back as the floats `9e+74`
  and `9e+75` (Gym writes its run config with PyYAML and reads it with OmegaConf). Every task id now carries the
  prefix `nucleo-`, and a test pushes the ids through the same round trip. A run of one task, `9e9q`, does not show it.
- In the agent image, Nucleo's `nucleo` environment sees the H100 (PyTorch 2.7.1, CUDA 12.8, compute capability 9.0)
  and the 12 GB of checkpoints are there. None of the paths the Dockerfile prunes exists, `/opt/nucleo_data` holds only
  the chemical component dictionary cache, and `/opt/nucleo_inputs` holds the 32 target folders and `targets.tsv`
  (input paths, cutoff and description, no reference or score). None of the 697 structure files in the image has the
  checksum of a reference, and none is named like a target outside the staged inputs.
- One real prediction: the `smoke.yaml` fleet spec (one checkpoint, PDB-1) on the staged 9E9Q inputs, 1 seed, 5
  samples, took about 90 seconds on the H100. Scored by the verifier image's own `/tests/test.sh`, the five models give
  best-of-5 TM 0.387 and lDDT 0.766. That is one checkpoint, with no templates and no curation, so it is a check of the
  path from the agent image to the verifier and not a baseline. For comparison the paper's five-member fleet reaches
  0.597 TM on this target.

Not yet done: a smoke rollout with a harness and a model, which is the only check that sees an agent follow the
playbook inside the sandbox (and that Gym's `gpus = 1` reaches the agent's sandbox; the Docker provider turns it into
`--gpus 1`, which works on this host when given by hand). `allowed_agents` in `dataset.toml` stays unset until a
rollout has worked. The `cpus`, `memory_mb`, `storage_mb` and timeout values are estimates to tune from the first
rollouts.

## Run it

Needs a Linux x86-64 host with an NVIDIA GPU, Docker and the NVIDIA Container Toolkit for the Docker sandbox. Gym
builds each image once on first use (on an H100 host the first build, both images and one oracle run, took about
17 minutes and 33 GB of disk beyond the 8 GB CUDA base image); with
`NEMO_GYM_BUILD_REPOSITORY` set it pushes them to that registry, which OpenSandbox needs.

```bash
# One target first: the oracle ships the reference as the bundle; the reward must be 1.
gym dataset validate environments/nucleo --sandbox docker --only-tasks nucleo-9e9q
# All 32 (leave out any that cannot reach 1 with --exclude-tasks and list them above).
gym dataset validate environments/nucleo --sandbox docker

# A few real rollouts with a harness; read the trajectory, the run summary and verifier/test-stdout.txt.
gym eval run environments/nucleo --agent <harness> --sandbox docker --model-type <model type> --limit 3
```

To regenerate `tasks.jsonl` and the per-task verifier tables of `dataset.toml` from a checkout of the pinned commit:

```bash
python benchmarks/nucleo_prepare/prepare_tasks.py --nucleo /path/to/nucleo
```

## Targets

`Fleet` and `Post-CASP` are the published best-of-5 scores of the paper's two reference systems.

| Task | Target | Cell | Cutoff | Fleet TM | Fleet lDDT | Post-CASP TM | Post-CASP lDDT |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `nucleo-23vw` | 23VW | external | 2025-06-30 | 0.589 | 0.783 | 0.750 | 0.812 |
| `nucleo-9cfn` | 9CFN | external | 2025-06-30 | 0.434 | 0.654 | 0.403 | 0.618 |
| `nucleo-9e74` | 9E74 | external | 2025-06-30 | 0.838 | 0.853 | 0.919 | 0.883 |
| `nucleo-9e75` | 9E75 | external | 2025-06-30 | 0.834 | 0.796 | 0.830 | 0.842 |
| `nucleo-9e9q` | 9E9Q | external | 2025-06-30 | 0.597 | 0.768 | 0.611 | 0.740 |
| `nucleo-9ebp` | 9EBP | external | 2025-06-30 | 0.541 | 0.814 | 0.566 | 0.830 |
| `nucleo-9g4j` | 9G4J | external | 2025-06-30 | 0.799 | 0.851 | 0.802 | 0.855 |
| `nucleo-9g4p` | 9G4P | external | 2025-06-30 | 0.455 | 0.656 | 0.496 | 0.687 |
| `nucleo-9g4qmono` | 9G4QMONO | external | 2025-06-30 | 0.550 | 0.699 | 0.540 | 0.779 |
| `nucleo-9g4r` | 9G4R | external | 2025-06-30 | 0.432 | 0.690 | 0.612 | 0.791 |
| `nucleo-9hrdmono` | 9HRDMONO | external | 2025-06-30 | 0.411 | 0.732 | 0.465 | 0.681 |
| `nucleo-9jfo` | 9JFO | external | 2025-06-30 | 0.310 | 0.594 | 0.667 | 0.705 |
| `nucleo-9k2z` | 9K2Z | external | 2025-06-30 | 0.625 | 0.642 | 0.674 | 0.678 |
| `nucleo-9k9g` | 9K9G | external | 2025-06-30 | 0.658 | 0.720 | 0.609 | 0.701 |
| `nucleo-9k9j` | 9K9J | external | 2025-06-30 | 0.865 | 0.737 | 0.854 | 0.763 |
| `nucleo-9kgg` | 9KGG | external | 2025-06-30 | 0.901 | 0.782 | 0.920 | 0.793 |
| `nucleo-9lec` | 9LEC | external | 2025-06-30 | 0.340 | 0.642 | 0.756 | 0.747 |
| `nucleo-9lel` | 9LEL | external | 2025-06-30 | 0.357 | 0.627 | 0.647 | 0.720 |
| `nucleo-9liq` | 9LIQ | external | 2025-06-30 | 0.906 | 0.887 | 0.919 | 0.871 |
| `nucleo-9m6cmono` | 9M6CMONO | external | 2025-06-30 | 0.518 | 0.837 | 0.665 | 0.904 |
| `nucleo-9m6dmono` | 9M6DMONO | external | 2025-06-30 | 0.475 | 0.657 | 0.583 | 0.817 |
| `nucleo-9na1` | 9NA1 | external | 2025-06-30 | 0.725 | 0.868 | 0.783 | 0.870 |
| `nucleo-9nam` | 9NAM | external | 2025-06-30 | 0.631 | 0.815 | 0.526 | 0.794 |
| `nucleo-9nbh` | 9NBH | external | 2025-06-30 | 0.463 | 0.710 | 0.234 | 0.680 |
| `nucleo-9nln` | 9NLN | external | 2025-06-30 | 0.567 | 0.760 | 0.493 | 0.817 |
| `nucleo-9rvp` | 9RVP | external | 2025-06-30 | 0.419 | 0.682 | 0.395 | 0.675 |
| `nucleo-9y4j` | 9Y4J | external | 2025-06-30 | 0.542 | 0.953 | 0.624 | 0.924 |
| `nucleo-mol11bamhidimer` | MOL11BAMHIDIMER | internal | 2026-04-29 | 0.274 | 0.541 | 0.268 | 0.488 |
| `nucleo-mol13` | MOL13 | internal | 2026-04-28 | 0.275 | 0.531 | 0.255 | 0.534 |
| `nucleo-mol14` | MOL14 | internal | 2026-04-29 | 0.321 | 0.537 | 0.444 | 0.612 |
| `nucleo-mol9` | MOL9 | internal | 2026-04-30 | 0.371 | 0.595 | 0.464 | 0.714 |
| `nucleo-tc19z` | TC19Z | internal | 2026-07-27 | 0.488 | 0.628 | 0.462 | 0.617 |
