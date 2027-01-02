# Web Recon

The policy sees one image (a web page, a painting or an Excalidraw diagram) and writes an HTML page (mode `html`) or an
Excalidraw scene as JSON (mode `excalidraw`). Headless Chromium renders the answer in a sandbox with no network, the
same way the reference was made. There is no judge model.

`visual` is the edge F0.5 between Sobel edge maps at three widths times a CIELAB colour score. Websites and diagrams
score `visual * text_f1`, the word F1 against the reference's visible text, and paintings score `visual`. A failed
answer or render scores 0. A sandbox or provider failure is masked (`mask_sample: true`), not scored 0.

## Data

`data/example.jsonl` holds two websites, one painting and two diagrams, with references in `data/refs`. `box/render.sh`
makes a reference image and its `ref_text.json` from a source page, scene or image.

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
