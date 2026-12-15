# Blender Video

The policy sees still frames of a short shot and writes a Blender Python (`bpy`) script that rebuilds it. The script
builds its scene in one sandbox, a second sandbox renders the saved scene with fixed settings, and a pixel-match reward
scores the frames against the reference frames. There is no judge model.

## Episode

1. The input holds the frames as images and a fields line such as `frames: 1,16,32,48 | fps: 24 | render: 192x108`.
2. The policy replies with the script in a fenced `python` block.
3. Build sandbox: Blender runs `box/box_pre.py`, the script as user `nobody`, then `box/box_save.py`. Root copies the
   saved scene out if it is a regular file within `max_scene_bytes`.
4. Render sandbox: Blender opens the scene with Python auto-execution off and `box/box_render.py` fixes the render
   settings, removes image and movie clip datablocks and renders the task's frames.
5. Reward: mean over frames of `0.5 * colour + 0.5 * structure` (CIELAB difference and three-scale luma SSIM), each
   normalised so a flat gray frame scores 0 and an exact match scores 1.

Every failure of the candidate scores 0 with a `failure_kind` (`no_script`, `script_error`, `no_scene`,
`scene_too_large`, `no_camera`, `render_error`, `timeout`). Only a sandbox or provider failure is retried and then
masked (`mask_sample: true`). Both sandboxes have no network.

## run_script tool

With `max_script_runs > 0` (3 in the default config) the policy may call `run_script(code)`. It runs the same two steps,
renders frame 1 at 128x72 and returns `returncode`, `status` and the end of Blender's output on a script failure, with
no image and no score. If the final reply has no `python` block, the last `run_script` code is graded. Set
`max_script_runs: 0` and the agent's `max_steps: 1` for the single-answer task.

## Data

`data/example.jsonl` holds five rows of procedurally generated scenes, with reference frames in `data/refs` and
instructions written by Kimi K3.1. Reference frames are checked against the SHA256 in each row's `task`.

## Run

Build a sandbox image from `sandbox_image/Dockerfile`, or use a plain Python image with `blender_archive`
(`box/make_blender_archive.sh`).

```bash
export BLENDER_VIDEO_REFERENCE_ROOT=/path/to/refs BLENDER_VIDEO_DATASET=/path/to/rows.jsonl \
  BLENDER_VIDEO_SANDBOX_IMAGE=blender-video-box:5.2.5
gym eval run --config resources_servers/blender_video/configs/blender_video.yaml --model-type vllm_model \
  --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml --split validation \
  --output results/blender_video.jsonl
```

## Licensing information

Code: Apache 2.0
Data: generated procedural scenes, no third-party content.

Dependencies
- nemo_gym: Apache 2.0
- numpy, scipy: BSD 3-Clause
- Pillow: MIT-CMU
- Blender (runs inside the sandbox only): GPL 2.0 or later
