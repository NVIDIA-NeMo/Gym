# Blender Video

The policy sees still frames of a short shot and writes a Blender Python (`bpy`) script that rebuilds it. The script
runs in a sandbox with no network, a second sandbox renders the saved scene with fixed settings, and the frames are
compared with the reference frames. There is no judge model.

Reward is the mean over frames of `0.5 * colour + 0.5 * structure` (CIELAB difference and three-scale luma SSIM), where
a flat gray frame scores 0 and an exact match scores 1. A failed script, scene or render scores 0. A sandbox or
provider failure is masked (`mask_sample: true`), not scored 0.

With `max_script_runs > 0` (3 in the default config) the policy can call `run_script(code)` to test a script and read
Blender's error output. Set `max_script_runs: 0` and the agent's `max_steps: 1` for single-answer grading.

## Data

`data/example.jsonl` holds five procedurally generated scenes, with reference frames in `data/refs` and instructions
written by Kimi K3.1.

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
