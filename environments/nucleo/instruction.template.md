Follow the Agentic Folding workflow `predict-and-select` (`/opt/nucleo/agentic/skills/predict-and-select/SKILL.md`) to predict the structure of one RNA target and ship five models. Its decision rules are in `/opt/nucleo/agentic/PLAYBOOK.md` and its formats, flags and sharp edges in `/opt/nucleo/agentic/REFERENCE.md`. Work from the Nucleo checkout, `/opt/nucleo`: load its environment with `cd /opt/nucleo && set -a && . ./.env && set +a && export NUCLEO_ROOT_DIR=$PWD`.

This is a benchmark run of the workflow, run unattended by an operator; nobody is watching and nobody will answer questions. The run is cut off after 4 hours of wall-clock time, and a run that has not shipped its bundle by then scores 0, so plan the campaign to finish with margin.

Target label (the benchmark's name for it; never look it up): {{ target }}
Description: {{ description }}
Mode: benchmark (is_benchmark: true). leakage_cutoff: {{ cutoff }}.
Web research is allowed for sources released before the cutoff; never the target's own entry, its paper or any later structure of it.
Output directory (out_dir, $RUN): /workspace/run

Inputs, staged copies; read `/opt/nucleo_inputs/{{ target }}/README.md` first:
- input JSON: `/opt/nucleo_inputs/{{ target }}/input.json`
- precomputed rMSA per chain: `/opt/nucleo_inputs/{{ target }}/msa/` (use these; do not run an MSA search)
- candidate templates, yours to use, ignore or replace with your own search: JohnTBM per-chain CSVs in `/opt/nucleo_inputs/{{ target }}/templates_johntbm/` and MMseqs per-chain CSVs with their hit tables in `/opt/nucleo_inputs/{{ target }}/templates_mmseqs/` (templates released before the target, the target's own entries removed)

Operating rules:
1. Compute. This sandbox has one NVIDIA GPU and no job scheduler: there is no LSF, so `bsub`, `bjobs` and `bwait` do not exist. Run the workflow's steps directly here, prediction pools on the GPU (`nvidia-smi` names its type; record it in your records), and use one GPU and one GPU process at a time. Run long jobs in the background with their output in a log under `$RUN` and poll them with short checks; do not hold one command open for hours.
2. When your workflow says to stop and ask before using the GPU, write the proposed campaign shape to `$RUN/CAMPAIGN_SHAPE.md`. The operator approves in advance any shape of at most 300 predictions in total, all arms together: write the file, record "pre-approved by the operator (<= 300 predictions)" in it, and continue without stopping. Fit the shape to that limit and to the time budget. Decide every other question by your workflow's rules and log the decision and its reason. The operator stages no sources: a paper or file you cannot fetch is unavailable for this run; record the gap and how it limits each decision, and continue rather than stopping to ask for it.
3. Some optional tools are not installed in this sandbox: x3dna-dssr, Phenix and the RibonanzaNet-SS weights. Where a rule names a tool that is missing, use the workflow's own fallback or skip the rule and log that you skipped it and why, as the PLAYBOOK describes.
4. Blind run. Do not look for, open or search reference structures or evaluation records of this target or of any other evaluation target, on this machine or online, and do not search for earlier predictions or studies of it beyond what your workflow's research rules allow. The documents your workflow cites (its playbook, references, `docs/`) are allowed even where they mention a past target. If your workflow tells you to search local prediction archives for the exact sequence, search only what is not on this list, and record that the list applied.
5. Do not score against ground truth: the benchmark scores the bundle afterwards, outside this sandbox.

Finish with the workflow's five-model bundle and its records in `$RUN`. The bundle is scored from `$RUN/bundle/expert/rank_01.pdb` to `rank_05.pdb`; if your workflow ships no expert bundle, from `$RUN/bundle/base/`. End with the bundle path and a one-paragraph summary.
