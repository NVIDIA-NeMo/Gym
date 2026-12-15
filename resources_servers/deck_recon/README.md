# Deck Recon

The policy sees images of a slide deck and writes a `python-pptx` script that saves `output.pptx`. The script runs in
one sandbox, a second sandbox converts the deck with LibreOffice and poppler the same way the reference images were
made, and a pixel-match reward scores each slide. There is no judge model.

## Episode

1. The input holds the slide images and a fields line with the slide count and the slide size in inches.
2. The policy replies with the script in a fenced `python` block.
3. Build sandbox: the script runs as user `nobody` with `python-pptx` and `numpy` installed offline from
   `deck_archive`. Root copies `output.pptx` out if it is a regular file within `max_deck_bytes`.
4. Convert sandbox: LibreOffice converts the deck to PDF and poppler renders each page at 960x540.
5. Reward: each slide scores `0.5 * colour + 0.5 * structure` (CIELAB difference and three-scale luma SSIM), normalised
   so the slide's flat mean colour scores 0 and an exact match scores 1. The deck score is the mean over the larger of
   the reference and rendered slide counts, so missing or extra slides score 0.

Every failure of the candidate scores 0 with a `failure_kind` (`no_script`, `script_error`, `no_output`,
`deck_too_large`, `convert_error`, `timeout`). Only a sandbox or provider failure is retried and then masked
(`mask_sample: true`). Both sandboxes have no network.

## run_script tool

With `max_script_runs > 0` (3 in the default config) the policy may call `run_script(code)`. It runs the same two steps
and returns `returncode`, `status`, `slides_rendered` and the end of the script's output on a failure, with no image
and no score. If the final reply has no `python` block, the last `run_script` code is graded. Set `max_script_runs: 0`
and the agent's `max_steps: 1` for the single-answer task.

## Data

`data/example.jsonl` holds five rows of generated decks (one to three slides), with reference slides in `data/refs`.
Reference images are checked against the SHA256 in each row's `task`. Render new references with the same archive.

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
