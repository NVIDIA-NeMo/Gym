# Deck Recon

The policy sees images of a slide deck, one per slide, and writes a `python-pptx` script that saves `output.pptx`. The
script runs in a fresh sandbox with no network, a second fresh sandbox converts the saved deck to PDF with LibreOffice
Impress and renders each page with poppler, the same way the reference images were made, and a programmatic pixel-match
reward scores each slide. There is no judge model. The script never runs in the sandbox that converts its deck, so
nothing it does in its own process (an early exit, files it writes, programs it replaces) reaches the slide images.

## Episode

1. The row's input holds the slide images and a fields line with the slide count and the slide size in inches.
2. The policy replies with the script in a fenced `python` block. With `max_script_runs > 0` it may first call the
   `run_script` tool (see below).
3. Build step: the server uploads the deck archive (`deck_archive`) into a plain Python sandbox, installs the
   `python-pptx` and `numpy` wheels offline and runs the script with a time limit. The script runs as the unprivileged
   user `nobody` (`setpriv --no-new-privs`) in a working directory only it can write, so it cannot change the
   root-owned tools the server uses next, and `timeout` sends SIGKILL 10 seconds after SIGTERM, so a script that
   ignores SIGTERM still ends inside the step. Root then copies `output.pptx`, only if it is a regular file and at most
   `max_deck_bytes` + 1 bytes of it, into a folder the script cannot reach, and the server downloads that copy.
4. Convert step: a second, fresh sandbox gets only `output.pptx` and the archive, installs LibreOffice Impress, poppler
   and the fonts from their `.deb` files, converts the deck with headless LibreOffice and renders each page at 960x540.
5. Each slide scores `0.5 * colour + 0.5 * structure` at 320x180 (CIELAB difference on a 32-pixel-wide thumbnail and
   luma SSIM at three scales), each normalised so the slide's own flat mean colour scores 0 and an exact match scores
   1. A slide that is one flat colour is its own flat baseline, so its terms are the raw scores and an exact match
   still scores 1. The deck score is the mean over the larger of the reference slide count and the number of pages the
   deck converted to, so a missing or extra slide scores 0.

Every exit code of either step is the candidate's outcome and scores 0 with a `failure_kind`: `deck_recon:no_script`,
`script_error` (the script exited non-zero, for any reason), `no_output` (it exited 0 without saving `output.pptx` as a regular file),
`deck_too_large`, `convert_error` (LibreOffice or poppler failed on the deck) and `timeout`. Only a sandbox or provider
failure before a measurement is retried (`inconclusive_verification_retries`) and then masked (`mask_sample: true`,
`verifier_error`). A failed sandbox stop keeps the measurement and is retried at shutdown.

## run_script tool

With `max_script_runs: 3` (the default config), the policy may call `run_script(code)` up to 3 times per episode. It
runs the script and the conversion the same way and returns the real result as JSON: `returncode` (the exit code of the
step that ended the run), `status` (`rendered`, `script_error`, `no_output`, `deck_too_large`, `convert_error`,
`timeout`), `output` (the tail of the script's error output when it failed) and `slides_rendered`. It returns no image
and no score. A later call returns `no_tries_left`, and a sandbox failure (`sandbox_error`) does not count against the
tries. A try is taken before the run starts, so overlapping calls cannot exceed the limit. The count is not part of a
checkpoint, so with `max_script_runs > 0` an episode restored from a checkpoint starts over. If the final
reply has no `python` block, the last `run_script` code is graded. Rows for this mode list the tool in
`responses_create_params.tools`. For the single-answer task set `max_script_runs: 0` and the agent's `max_steps: 1`.

## Data

`data/example.jsonl` holds five example rows (one to three slides each) with their references under `data/refs`, and
`data/example_rollouts.jsonl` holds one rollout of each. Bring your own rows for training or evaluation. Each row holds
`responses_create_params` (the instruction, the slide images and the fields line) and a `task` (schema in
`task_data.py`):

```json
{"task_id": "deck_0001", "source_split": "train", "slides": 3, "width_in": 13.333, "height_in": 7.5,
 "reference_slides": ["deck_0001/slide-1.png", "..."], "reference_sha256": ["...", "..."],
 "license": "...", "attribution": "...", "source_url": "..."}
```

Reference images stay on the server host under `reference_root` (relative paths resolve from the repository root)
and are checked against their SHA256 before scoring.
Render them with the same archive and commands so fonts and layout match. Only use decks whose license allows it, and
record it per row.

## Sandbox

Build the archive with `box/make_archive.sh` inside a container of the exact sandbox image (the config default is
`python:3.12-slim` pinned by digest) and save it as `resources_servers/deck_recon/deck-box-archive.tar.gz`, or point
`DECK_RECON_ARCHIVE` at it. Candidate code only runs in a sandbox (a `local` provider is refused), and every box is
started with no network: the server refuses a provider that cannot enforce that.

```bash
docker run --rm -v "$PWD/out:/out" -v "$PWD/resources_servers/deck_recon/box:/box" \
  python:3.12-slim@sha256:aa943ce411423c7582288f18707ff66eddcbaeb510502d747a72aeb34f30d159 bash /box/make_archive.sh
cp out/deck-box-archive.tar.gz resources_servers/deck_recon/
```

```bash
export DECK_RECON_REFERENCE_ROOT=/path/to/refs DECK_RECON_DATASET=/path/to/rows.jsonl \
  DECK_RECON_SANDBOX_IMAGE=<python image by digest> DECK_RECON_ARCHIVE=/path/to/deck-box-archive.tar.gz
gym eval run --config resources_servers/deck_recon/configs/deck_recon.yaml --model-type vllm_model \
  --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml --split validation \
  --output results/deck_recon.jsonl
```

## Licensing information

Code: Apache 2.0
Data: rows record the license of their source deck. The example rows are generated decks (procedural deck generator,
words from the Electronic Frontier Foundation large wordlist, CC BY 3.0 US).

Dependencies
- nemo_gym: Apache 2.0
- numpy, scipy: BSD 3-Clause
- Pillow: MIT-CMU
- python-pptx (inside the sandbox only): MIT
- LibreOffice (inside the sandbox only): MPL 2.0
- poppler (inside the sandbox only): GPL 2.0 or later
