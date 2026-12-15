# Web Recon

The policy sees one image, a web page, a painting or an Excalidraw diagram, and writes either an HTML page (mode
`html`) or an Excalidraw scene as JSON (mode `excalidraw`). The answer is rendered by headless Chromium in a fresh
sandbox with no network, the same way the reference was made, and a programmatic reward scores the render. There is
no judge model.

## Episode

1. The row's input holds the target image and the canvas size.
2. The policy replies with the answer in a fenced `html` block (mode `html`) or `json` block (mode `excalidraw`). The
   last block of that language in the final reply is graded, and inline reasoning, if any, must be closed.
3. The server uploads the web box archive (`web_archive`) into the sandbox and runs `render.sh` at the task's width
   and height:
   - `html`: one page load with scripts on, driven over the DevTools pipe by `box/render_html.py`. After 5 s of
     virtual time the page is paused, captured, and read once by `box/vistext.js` in an isolated world, so page
     scripts cannot change what the reader sees or what it reports. A word is a candidate if its font is at least
     6 px, it is not hidden, and at least half of its text node's box is inside the viewport and every clipping
     ancestor.
   - `excalidraw`: the scene drawn by `@excalidraw/utils` `exportToCanvas`, fit to the canvas with a 20 px margin. A
     text element that lacks its measured `width`, `height` or `baseline` gets the value Excalidraw would store
     (without a baseline, 0.1.2 draws no text). A text element is a candidate if it is not deleted, its opacity is at
     least 10, and its font is at least 6 px after the fit.
   - A candidate counts as visible text only if its glyphs show (`box/inkvis.js`). The page (its own scripts now
     disabled) or the scene is drawn twice more, changing only the candidates: once with them hidden and once with each in its
     own colour. A pixel shows a candidate's glyphs where the second drawing departs from the first towards that
     candidate's colour, and where the real render differs from the first, so the real glyphs stand out from what is
     behind them. An HTML word needs such pixels on at least 2 percent of its box. An Excalidraw text element needs
     at least half of the pixels it draws when drawn alone. Text under other content (including other text), text in
     its background's colour, and transparent text do not count.
4. The score:
   - `visual`: the mean edge F0.5 between Sobel edge maps (1 px tolerance) at widths 640, 320 and 160, times a colour
     score (1 minus the mean CIELAB distance on a 32 px grid over 40). A blank, flat or blurred render scores about 0.
   - Websites and diagrams score `visual * text_f1`, where `text_f1` is the word-bag F1 between the visible text of
     the render and of the reference. A reference with fewer than `min_reference_words` words is scored on `visual`
     alone.
   - Paintings score `visual` alone (`painting_visual: edge`, the default), or with `painting_visual: flat_baseline`
     0.5 colour plus 0.5 luma SSIM at three scales, each normalised so the painting's own flat mean colour scores 0
     (a painting that is one flat colour keeps the raw scores, so an exact match scores 1).

Measured failures score 0 with a `failure_kind`: `web_recon:no_answer` (no fenced block, or the generation ran out of
budget), `answer_error` (the scene is not a JSON object with an `elements` list, or the Excalidraw export failed),
`no_output`, `timeout` and `render_error` (any other non-zero exit of the render, for example the browser gave no
image or the process was killed). A sandbox or provider failure before a
measurement is retried (`inconclusive_verification_retries`) and then masked (`mask_sample: true`, `verifier_error`).

## Data

`data/example.jsonl` holds five example rows: two websites, one painting and two diagrams, with their references under
`data/refs`. `data/example_rollouts.jsonl` holds one rollout of each. Bring your own rows for training or evaluation.
Each row holds `responses_create_params` (the instruction and the target image) and a `task` (schema in
`task_data.py`):

```json
{"task_id": "web_0001", "source_split": "train", "domain": "website", "mode": "html", "width": 1024,
 "height": 768, "reference_image": "web_0001/ref.png", "reference_sha256": "...",
 "license": "...", "attribution": "...", "source_url": "..."}
```

Reference images stay on the server host under `reference_root` (relative paths resolve from the repository root)
and are checked against their SHA256 before scoring.
For websites and diagrams, `ref_text.json` in the same directory holds the reference's visible text as a JSON list of
strings. Make both with `render.sh` in the same box: `html` for a source page, `excalidraw` for a source scene (each
prints a `TEXT` line with the visible text as base64 JSON), and `image` for a painting, which stretches the source image
to the canvas. Only use sources whose license allows it, and record it per row.

## Sandbox

Build the archive with `box/build_webbox.sh <out.tgz>`. It fetches `@excalidraw/utils` 0.1.2 (the browser bundle) and
0.1.8 (the Virgil and Cascadia fonts) from the npm registry, checks both against pinned SHA256 values, and packs them
with `render.sh` and the page wrappers. The sandbox image needs the Playwright Chromium headless shell under
`/ms-playwright` and `python3`, for example `mcr.microsoft.com/playwright/python` pinned by digest. Candidate answers
only render in a sandbox (a `local` provider is refused), and every box is created with no network: the server
refuses a provider that cannot enforce that.

```bash
export WEB_RECON_REFERENCE_ROOT=/path/to/refs WEB_RECON_DATASET=/path/to/rows.jsonl \
  WEB_RECON_SANDBOX_IMAGE=<playwright image by digest> WEB_RECON_ARCHIVE=/path/to/webbox.tgz
gym eval run --config resources_servers/web_recon/configs/web_recon.yaml --model-type vllm_model \
  --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml --split validation \
  --output results/web_recon.jsonl
```

## Licensing information

Code: Apache 2.0
Data: rows record the license of their source. The example rows use two WebSight pages (CC BY 4.0,
HuggingFaceM4/WebSight), one Cleveland Museum of Art open access painting (CC0) and two generated Excalidraw scenes
(wordlist by the Electronic Frontier Foundation, CC BY 3.0 US).

Dependencies
- nemo_gym: Apache 2.0
- numpy, scipy: BSD 3-Clause
- Pillow: MIT-CMU
- @excalidraw/utils (fetched by `box/build_webbox.sh`, inside the sandbox only): MIT
- Virgil and Cascadia Code fonts (fetched by `box/build_webbox.sh`, inside the sandbox only): SIL Open Font License 1.1
- Chromium headless shell (in the sandbox image only): BSD 3-Clause
