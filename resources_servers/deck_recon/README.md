# Deck Recon

The policy sees images of a slide deck, one per slide, and writes a `python-pptx` script that saves `output.pptx`. The
script runs in a fresh sandbox with egress denied, LibreOffice Impress converts the deck to PDF and poppler renders each
page, the same way the reference images were made, and a programmatic pixel-match reward scores each slide. There is no
judge model.

## Episode

1. The row's input holds the slide images and a fields line with the slide count and the slide size in inches.
2. The policy replies with the script in a fenced `python` block. With `max_script_runs > 0` it may first call the
   `run_script` tool (see below).
3. The server uploads the deck archive (`deck_archive`) into a plain Python sandbox and installs it offline:
   LibreOffice Impress, poppler and fonts as `.deb` files plus the `python-pptx` and `numpy` wheels. It runs the
   script with a time limit, converts `output.pptx` with headless LibreOffice and renders each page at 960x540.
4. Each slide scores `0.5 * colour + 0.5 * structure` at 320x180 (CIELAB difference on a 32-pixel-wide thumbnail and
   luma SSIM at three scales), each normalised so the slide's own flat mean colour scores 0 and an exact match scores
   1. The deck score is the mean over the larger of the two slide counts, so a missing or extra slide scores 0.

Measured failures score 0 with a `failure_kind`: `deck_recon:no_script`, `script_error` (the script raised),
`no_output` (no `output.pptx`), `convert_error` and `timeout`. A sandbox or provider failure before a measurement is
retried (`inconclusive_verification_retries`) and then masked (`mask_sample: true`, `verifier_error`).

## run_script tool

With `max_script_runs: 3` (the default config), the policy may call `run_script(code)` up to 3 times per episode. It
runs the script and the conversion in the same sandbox setup and returns the real result as JSON: `returncode` (the
script's own exit code), `status` (`rendered`, `script_error`, `no_output`, `convert_error`, `timeout`), `output` (the
tail of the script's error output when it raised) and `slides_rendered`. It returns no image and no score. A later
call returns `no_tries_left`, and a sandbox failure (`sandbox_error`) does not count against the tries. If the final
reply has no `python` block, the last `run_script` code is graded. Rows for this mode list the tool in
`responses_create_params.tools`. For the single-answer task set `max_script_runs: 0` and the agent's `max_steps: 1`.

## Data

No dataset ships with this server. Each row holds `responses_create_params` (the instruction, the slide images and the
fields line) and a `task`:

```json
{"task_id": "deck_0001", "source_split": "train", "slides": 3, "width_in": 13.333, "height_in": 7.5,
 "reference_slides": ["deck_0001/slide-1.png", "..."], "reference_sha256": ["...", "..."],
 "license": "...", "attribution": "...", "source_url": "..."}
```

Reference images stay on the server host under `reference_root` and are checked against their SHA256 before scoring.
Render them with the same archive and commands so fonts and layout match. Only use decks whose license allows it, and
record it per row.

## Sandbox

Build the archive with `box/make_archive.sh` inside a container of the exact sandbox image (for example
`python:3.12-slim` pinned by digest), then point `DECK_RECON_ARCHIVE` at it. Candidate code only runs in a sandbox (a
`local` provider is refused), and every box is created with a deny-all egress policy.

```bash
export DECK_RECON_REFERENCE_ROOT=/path/to/refs DECK_RECON_DATASET=/path/to/rows.jsonl \
  DECK_RECON_SANDBOX_IMAGE=<python image by digest> DECK_RECON_ARCHIVE=/path/to/deck-box-archive.tar.gz
gym eval run --config resources_servers/deck_recon/configs/deck_recon.yaml --model-type vllm_model \
  --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml --split validation \
  --output results/deck_recon.jsonl
```

## Licensing information

Code: Apache 2.0
Data: none included. Rows record the license of their source deck.

Dependencies
- nemo_gym: Apache 2.0
- numpy, scipy: BSD 3-Clause
- Pillow: MIT-CMU
- python-pptx (inside the sandbox only): MIT
- LibreOffice (inside the sandbox only): MPL 2.0
- poppler (inside the sandbox only): GPL 2.0 or later
