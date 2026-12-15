# Web Recon

The policy sees one image (a web page, a painting or an Excalidraw diagram) and writes an HTML page (mode `html`) or an
Excalidraw scene as JSON (mode `excalidraw`). Headless Chromium renders the answer in a sandbox the same way the
reference was made, and a programmatic reward scores the render. There is no judge model.

## Episode

1. The input holds the target image and the canvas size.
2. The policy replies with a fenced `html` or `json` block. The last block of that language is graded.
3. `box/render.sh` renders the answer in a sandbox with no network:
   - `html`: `box/render_html.py` loads the page with scripts on for 5 s of virtual time, then captures it and reads
     its text with `box/vistext.js` in an isolated world.
   - `excalidraw`: `box/exwrap.html` draws the scene with `@excalidraw/utils` `exportToCanvas`.
   - A word counts as visible only if its glyphs show in the render (`box/inkvis.js`), so covered, transparent or
     background-coloured text does not count.
4. Reward: `visual` is the mean edge F0.5 between Sobel edge maps at three widths times a CIELAB colour score.
   Websites and diagrams score `visual * text_f1`, the word F1 between the visible text of the render and the
   reference. Paintings score `visual` (or `painting_visual: flat_baseline`, colour plus SSIM against a flat baseline).

Every failure of the answer scores 0 with a `failure_kind` (`no_answer`, `answer_error`, `no_output`, `timeout`,
`render_error`). Only a sandbox or provider failure is retried and then masked (`mask_sample: true`).

## Data

`data/example.jsonl` holds five rows: two websites, one painting and two diagrams, with references in `data/refs`.
Reference images are checked against the SHA256 in each row's `task`. For websites and diagrams `ref_text.json` holds
the reference's visible text. `render.sh` makes both from a source page, scene or image (`html`, `excalidraw`,
`image`).

## Run

Build the box archive with `box/build_webbox.sh <out.tgz>` (it fetches `@excalidraw/utils` and its fonts from npm and
checks their SHA256). The sandbox image needs the Playwright Chromium headless shell and `python3`.

```bash
bash resources_servers/web_recon/box/build_webbox.sh webbox.tgz
export WEB_RECON_ARCHIVE=$PWD/webbox.tgz WEB_RECON_DATASET=$PWD/resources_servers/web_recon/data/example.jsonl
gym eval run --config resources_servers/web_recon/configs/web_recon.yaml --model-type vllm_model \
  --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml --split validation \
  --output results/web_recon.jsonl
```

## Licensing information

Code: Apache 2.0
Data: two WebSight pages (CC BY 4.0, HuggingFaceM4/WebSight), one Cleveland Museum of Art open access painting (CC0)
and two generated Excalidraw scenes (Electronic Frontier Foundation wordlist, CC BY 3.0 US).

Dependencies
- nemo_gym: Apache 2.0
- numpy, scipy: BSD 3-Clause
- Pillow: MIT-CMU
- @excalidraw/utils (inside the sandbox only): MIT
- Virgil and Cascadia Code fonts (inside the sandbox only): SIL Open Font License 1.1
- Chromium headless shell (in the sandbox image only): BSD 3-Clause
