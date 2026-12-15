# Blender Video

The policy sees still frames of a short shot (a film shot or a rendered 3D scene) and writes a Blender Python (`bpy`)
script that rebuilds it. The script builds its scene in a fresh sandbox, a second fresh sandbox renders the saved scene
with fixed settings, and a programmatic pixel-match reward scores the frames against the reference frames. There is no
judge model.

## Episode

1. The row's input holds the frames as images and a fields line such as `frames: 1,16,32,48 | fps: 24 | render: 192x108`.
2. The policy replies with the script in a fenced `python` block. With `max_script_runs > 0` it may first call the
   `run_script` tool (see below).
3. Build step, in a fresh sandbox: Blender runs headless `box/box_pre.py` (empty factory scene, 24 fps, frames 1-48),
   then the candidate script, then `box/box_save.py`, which saves the scene. Blender runs as the unprivileged user
   `nobody` (`setpriv --no-new-privs`), so the script cannot change the root-owned tools the server uses next, and
   `timeout` sends SIGKILL 10 seconds after SIGTERM, so a script that ignores SIGTERM still ends inside the step. Root
   then copies the saved scene, only if it is a regular file and at most `max_scene_bytes` + 1 bytes of it, into a
   folder the script cannot reach, and the server downloads that copy.
4. Render step, in a second fresh sandbox that never holds the candidate's code: Blender opens the saved scene with
   Python auto-execution disabled and runs `box/box_render.py`. It fixes every setting the reward depends on (Cycles
   on CPU, samples from the config, seed 0, Standard view transform, no motion blur, compositor or sequencer), deletes
   all image and movie clip datablocks so pixels come from geometry, materials, procedural textures and lights only,
   and renders the task's frames. Animation must live in the scene (keyframes, simple drivers): Python handlers the
   script registers do not survive the save.
5. The reward is the mean over frames of `0.5 * colour + 0.5 * structure`: CIELAB difference on a small thumbnail and
   luma SSIM at three scales, each normalised so a flat 50 percent gray frame (`anchor: gray`) or the reference's own
   flat mean colour (`anchor: mean`) scores 0 and an exact match scores 1. When the reference itself equals the anchor
   (a flat reference), the part is scored unnormalised, so an exact match still scores 1.

Every exit code of either step is a measured failure that scores 0 with a `failure_kind`: `blender_video:no_script`,
`script_error` (the script raised or exited non-zero), `no_scene` (no regular scene file was saved),
`scene_too_large` (over `max_scene_bytes`), `no_camera`, `render_error` and `timeout`. Only a sandbox or provider
failure before a measurement (an exec with no exit code) is retried (`inconclusive_verification_retries`) and then
masked (`mask_sample: true`, `verifier_error`). A failed sandbox stop keeps the measurement and is retried at
shutdown. Both sandboxes start with no network: the server applies the provider's `no_network` rule and refuses a
provider that cannot apply it.

## run_script tool

With `max_script_runs: 3` (the default config), the policy may call `run_script(code)` up to 3 times per episode. It
runs the script through the same two steps, renders frame 1 at 128x72 with 1 sample, and returns the real result as
JSON: `returncode` (the exit code of the step that ended the run), `status` (`rendered`, `script_error`, `no_scene`,
`scene_too_large`, `no_camera`, `render_error`, `timeout`), and `output` (the last 1500 characters of Blender's output
when the script failed). It returns no image and no score. A later call
returns `no_tries_left`, and a sandbox failure (`sandbox_error`) does not count against the tries. A try is taken
before the run starts, so overlapping calls cannot exceed the limit. The count is not part of a checkpoint, so with
`max_script_runs > 0` an episode restored from a checkpoint starts over. If the final reply has no `python` block, the
last `run_script` code is graded. Rows for this mode list the tool in
`responses_create_params.tools`. For the single-answer task set `max_script_runs: 0` and the agent's `max_steps: 1`.

## Data

`data/example.jsonl` holds five example rows: procedural scenes rendered in Blender by a scene generator (no
third-party content), with their reference frames in `data/refs` and the instruction text written by Kimi K3.1.
`data/example_rollouts.jsonl` holds one rollout per example row. Each row holds `responses_create_params` (the instruction, the frames as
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
with `box/make_blender_archive.sh` and uploaded into each box. Every box starts with no network.

```bash
docker build -t blender-video-box:5.2.5 -f resources_servers/blender_video/sandbox_image/Dockerfile <dir with blender-5.2.5-linux-x64/>
export BLENDER_VIDEO_REFERENCE_ROOT=/path/to/refs BLENDER_VIDEO_DATASET=/path/to/rows.jsonl \
  BLENDER_VIDEO_SANDBOX_IMAGE=blender-video-box:5.2.5
gym eval run --config resources_servers/blender_video/configs/blender_video.yaml --model-type vllm_model \
  --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml --split validation \
  --output results/blender_video.jsonl
```

## Licensing information

Code: Apache 2.0
Data: the example rows and reference frames are generated procedural scenes with no third-party content. Other rows
record the license of their source material.

Dependencies
- nemo_gym: Apache 2.0
- numpy, scipy: BSD 3-Clause
- Pillow: MIT-CMU
- Blender (runs inside the sandbox only): GPL 2.0 or later
