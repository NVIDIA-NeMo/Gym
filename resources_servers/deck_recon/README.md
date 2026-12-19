# Deck Recon

The policy sees images of a slide deck and writes a `python-pptx` script that saves `output.pptx`. The script runs in
a sandbox with no network, and a second sandbox renders the deck with LibreOffice and poppler the same way the
reference slides were made. There is no judge model.

Each slide scores `0.5 * colour + 0.5 * structure` (CIELAB difference and three-scale luma SSIM), where the slide's flat
mean colour scores 0 and an exact match scores 1, and missing or extra slides score 0. A failed script or conversion
scores 0. A sandbox or provider failure is masked (`mask_sample: true`), not scored 0.

With `max_script_runs > 0` (3 in the default config) the policy can call `run_script(code)` to test a script and read
its error output. Set `max_script_runs: 0` and the agent's `max_steps: 1` for single-answer grading.

## Data

`data/example.jsonl` holds five generated decks (one to three slides), with reference slides in `data/refs`. Render new
references with the same archive.

## Run

Build the archive in a container of the sandbox image (the config default is `python:3.12-slim` pinned by digest).

```bash
docker run --rm -v "$PWD/out:/out" -v "$PWD/resources_servers/deck_recon/box:/box" \
  python:3.12-slim@sha256:aa943ce411423c7582288f18707ff66eddcbaeb510502d747a72aeb34f30d159 bash /box/make_archive.sh
export DECK_RECON_ARCHIVE=$PWD/out/deck-box-archive.tar.gz DECK_RECON_DATASET=/path/to/rows.jsonl
gym eval run --config resources_servers/deck_recon/configs/deck_recon.yaml --model-type vllm_model \
  --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml --split validation \
  --output results/deck_recon.jsonl
```

## Licensing information

Code: Apache 2.0
Data: generated decks with words from the Electronic Frontier Foundation large wordlist (CC BY 3.0 US).

Dependencies
- nemo_gym: Apache 2.0
- numpy, scipy: BSD 3-Clause
- Pillow: MIT-CMU
- python-pptx (inside the sandbox only): MIT
- LibreOffice (inside the sandbox only): MPL 2.0
- poppler (inside the sandbox only): GPL 2.0 or later
