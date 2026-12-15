# Blender Video

The policy sees still frames of a short shot (a film shot or a rendered 3D scene) and writes a Blender Python (`bpy`)
script that rebuilds it. The script runs in a fresh sandbox, the server renders the matched frames with fixed settings,
and a programmatic pixel-match reward scores them against the reference frames. There is no judge model.

## Episode

1. The row's input holds the frames as images and a fields line such as `frames: 1,16,32,48 | fps: 24 | render: 192x108`.
2. The policy replies with the script in a fenced `python` block. With `max_script_runs > 0` it may first call the
   `run_script` tool (see below).
3. In the sandbox, Blender runs headless: `box/box_pre.py` (empty factory scene, 24 fps, frames 1-48), then the
   candidate script, then `box/box_render.py`. The render script fixes every setting the reward depends on (Cycles on
   CPU, samples from the config, seed 0, Standard view transform, no motion blur, compositor or sequencer), deletes all
   image and movie clip datablocks so pixels come from geometry, materials, procedural textures and lights only, and
   renders the task's frames.
4. The reward is the mean over frames of `0.5 * colour + 0.5 * structure`: CIELAB difference on a small thumbnail and
   luma SSIM at three scales, each normalised so a flat 50 percent gray frame (`anchor: gray`) or the reference's own
   flat mean colour (`anchor: mean`) scores 0 and an exact match scores 1.

Measured failures score 0 with a `failure_kind`: `blender_video:no_script`, `script_error` (the script raised),
`no_camera`, `render_error` and `timeout`. A sandbox or provider failure before a measurement is retried
(`inconclusive_verification_retries`) and then masked (`mask_sample: true`, `verifier_error`).

## run_script tool

With `max_script_runs: 3` (the default config), the policy may call `run_script(code)` up to 3 times per episode. It
runs the script in the same sandbox setup, renders frame 1 at 128x72 with 1 sample, and returns the real result as
JSON: `returncode`, `status` (`rendered`, `script_error`, `no_camera`, `render_error`, `timeout`), and `output` (the
last 1500 characters of Blender's output when the script raised). It returns no image and no score. A later call
returns `no_tries_left`, and a sandbox failure (`sandbox_error`) does not count against the tries. If the final reply
has no `python` block, the last `run_script` code is graded. Rows for this mode list the tool in
`responses_create_params.tools`. For the single-answer task set `max_script_runs: 0` and the agent's `max_steps: 1`.

## Data

No dataset ships with this server. Each row holds `responses_create_params` (the instruction, the frames as
`input_image` parts and the fields line) and a `task`:

```json
{"task_id": "shot_0001", "source_split": "train", "frames": [1, 16, 32, 48], "width": 192, "height": 108,
 "reference_frames": ["shot_0001/f0001.png", "..."], "reference_sha256": ["...", "..."],
 "license": "CC BY 3.0", "attribution": "...", "source_url": "..."}
```

Reference frames stay on the server host under `reference_root` and are checked against their SHA256 before scoring.
Only use source material whose license allows it, and record it per row.

## Sandbox

Candidate code only runs in a sandbox (a `local` provider is refused). Use an image built from
`sandbox_image/Dockerfile` (Blender at `/opt/blender/blender`), or a plain Python image plus `blender_archive`, built
with `box/make_blender_archive.sh` and uploaded into each box. Deny all egress for these boxes in the provider config.

```bash
export BLENDER_VIDEO_REFERENCE_ROOT=/path/to/refs BLENDER_VIDEO_DATASET=/path/to/rows.jsonl \
  BLENDER_VIDEO_SANDBOX_IMAGE=<image>
gym eval run --config resources_servers/blender_video/configs/blender_video.yaml --model-type vllm_model \
  --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml --split validation \
  --output results/blender_video.jsonl
```

## Licensing information

Code: Apache 2.0
Data: none included. Rows record the license of their source material.

Dependencies
- nemo_gym: Apache 2.0
- numpy, scipy: BSD 3-Clause
- Pillow: MIT-CMU
- Blender (runs inside the sandbox only): GPL 2.0 or later
