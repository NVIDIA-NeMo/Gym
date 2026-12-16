# 3DCodeBench

3DCodeBench asks a coding agent to write Blender 5.0 Python that builds a specific object. Gym supports the publisher’s two coding-agent tracks. Each contains the same 212 categories at seed 0. Report the tracks separately.

| Track | What OpenCode receives | Published agent budget |
| --- | --- | --- |
| `text_to_3d` | The released object description in the coding-agent prompt | 900 s per object |
| `image_to_3d` | The released image prompt and four PNGs at 45°, 135°, 225° and 315°, available through OpenCode’s Read tool | 600 s per object |

Preparation reads the exact prompts archived for the publisher’s GPT-5.5 coding-agent runs. It maps the publisher’s workspace and Blender executable paths to the sandbox. For the image track it adds the four local image paths. The reference factory is available to the Harbor oracle. OpenCode receives the instruction and the track’s inputs. The separate verifier receives only the submitted Python file from the agent workspace.

Gym grades **executability** for each task. An unprivileged Blender 5.0.0 process runs the submitted Python in an empty scene and saves the active scene as a `.blend` file. The verifier stops any remaining child processes, then runs the pinned publisher renderer under a different user in a private directory. The renderer loads the objects and collections into a clean scene with automatic Python execution disabled. It counts meshes and produces the four 512 × 512 PNGs. Only the renderer’s log and views are used for grading and offline scoring.

A pass requires a mesh and all four views. Missing scripts, Python exceptions and empty scenes score zero. If the build or render fails, the verifier checks a known cube in separate working directories under separate users. A failed control indicates an unavailable verifier. The result includes `execution.json`, the publisher’s render log when available, and each completed view in the turn’s verifier logs. The mean reward is the executability pass rate. A script can pass and still produce the wrong shape.

The offline scorer compares the four renders with the four published reference views using SigLIP-2 or DINOv3. This applies to both tracks, including text-to-3D. It reports both the conditional mean over objects with all four paired views and the penalized mean across the prepared selection. Executability and these similarity metrics require no LLM judge. The upstream suite also defines Chamfer distance, Uni3D, and LLM judging. Those are outside the metrics implemented here.

## Build the runtime

Build on an amd64 Docker builder from the Gym repository root. Set `IMAGE` to an image your sandbox provider can pull. The base is Gym’s OpenCode 1.17.11 image with its offline plugin dependencies. The benchmark layer verifies the Blender 5.0.0 archive and installs the pinned Python dependencies used by the released object scripts, including SciPy, scikit-image, Shapely and trimesh.

```bash
docker build --platform linux/amd64 -t visual-coding-opencode:local \
    resources_servers/visual_coding_opencode/sandbox_image
docker build --platform linux/amd64 -t "$IMAGE" benchmarks/three_d_codebench/harbor
docker push "$IMAGE"
```

## Prepare and run

Use Python 3.13 from the repository root. The preparation step downloads from the pinned dataset and code releases. It creates one task folder per category and publishes the directory when the selected track is complete. Add `--case ArmChair_seed0` to prepare one object. Use an empty destination for each preparation. Regenerate existing task folders to include the isolated scene builder and loader.

```bash
TRACK=image_to_3d
TASKS="results/three_d_codebench/prepared/opencode/$TRACK"
python -m benchmarks.three_d_codebench.prepare --track "$TRACK" --image "$IMAGE" --output "$TASKS"

gym dataset validate "$TASKS" --sandbox opensandbox --config "$SANDBOX_CONFIG" --exclude-tasks FanCoral_seed0
gym eval run "$TASKS" --agent opencode_agent --sandbox opensandbox --model-type vllm_model \
    --config benchmarks/three_d_codebench/opencode.yaml \
    --config "$SANDBOX_CONFIG" --config "$MODEL_CONFIG" \
    --num-repeats 1 --output "results/three_d_codebench/runs/opencode/$TRACK/rollouts.jsonl"
```

Use a CPU OpenSandbox pool that enforces network policy and declare that capability in the deployment overlay. Set `OPENSANDBOX_DOMAIN` and `OPENSANDBOX_API_KEY`. The agent can reach the Gym model server. The separate verifier runs offline. Set `policy_model_name`, `policy_base_url` and `policy_api_key` in the model overlay for the served checkpoint. The OpenCode preset uses image-capable tool results and a 131,072-token context with output bounded by the remaining context. The published prompts suggest four or five iterations. The task time budget bounds the agent session.

## Reference-solution validation

The two tracks use the same 212 released reference programs and verifier files. With separate Blender 5.0.0 processes for building and rendering, 211 of the 212 reference programs produced all four views. The validation command above skips the following published reference failures. Both model evaluation tracks include every prepared object. For a smaller dataset, supply only exclusions present in that selection.

- `FanCoral_seed0`. The released script calculates an endpoint count of one and supplies five fixed endpoint IDs when constructing a sparse graph. SciPy rejects the different index and weight array lengths. Running the script directly in Blender 5.0.0 reproduces the error. https://huggingface.co/datasets/YipengGao/3DCode/blob/b9ebb354234efcec00573e31917a07fe11603742/3DCodeBench/FanCoral_seed0/FanCoral_seed0.py

## Score visual similarity

Use the matching prepared track and one completed repeat. The scorer checks per-object coverage and rejects masked grades. Text-track references are downloaded only when scoring.

Both SigLIP-2 and DINOv3 use the available views for each object. For example, if Blender times out after rendering two views, the object earns zero for executability. The publisher’s penalized mean includes its similarity score from those two views. An object with no paired views contributes zero. The conditional mean includes only objects with all four paired views.

Install PyTorch, a matching torchvision build, Transformers, SciPy, NumPy and Pillow in the scoring environment. The pinned publisher scorer loads its encoder from Hugging Face or from a local weights directory supplied with `--encoder-id`. DINOv3 requires access to the publisher’s gated weights.

```bash
git clone https://github.com/gaoypeng/3dcodebench.git /tmp/3dcodebench
git -C /tmp/3dcodebench checkout --detach ed9b49432de0b9c0ef3cadcb242f121edfc5acb4
python -m benchmarks.three_d_codebench.score_views \
    --dataset "$TASKS" --rollouts "results/three_d_codebench/runs/opencode/$TRACK/rollouts.jsonl" \
    --checkout /tmp/3dcodebench --encoder dinov3 \
    --output "results/three_d_codebench/runs/opencode/$TRACK/dinov3.json"
```

## Sources

- Project and paper. https://www.3dcodebench.com/ and https://arxiv.org/abs/2606.01057
- Released benchmark, inputs and archived coding-agent prompts. The dataset card declares MIT and credits Infinigen. The 12,720-instance training corpus is a separate release within the same repository. https://huggingface.co/datasets/YipengGao/3DCode/tree/b9ebb354234efcec00573e31917a07fe11603742
- Code release, Apache-2.0. Preparation fetches `core/render.py` with its license. The offline scorer uses `metrics/image_similarity.py` from the same revision. https://github.com/gaoypeng/3dcodebench/tree/ed9b49432de0b9c0ef3cadcb242f121edfc5acb4

## Single-turn evaluation

Prepare a separate dataset for the single-turn mode and select the simple agent. For either track, run the following from the repository root.

```bash
TRACK=image_to_3d
TASKS="results/three_d_codebench/prepared/single_turn/$TRACK"
python -m benchmarks.three_d_codebench.prepare --single-turn --track "$TRACK" --image "$IMAGE" --output "$TASKS"
gym eval run "$TASKS" --agent simple_agent --sandbox opensandbox --model-type vllm_model \
    --config benchmarks/three_d_codebench/single_turn.yaml \
    --config "$SANDBOX_CONFIG" --config "$MODEL_CONFIG" \
    --num-repeats 1 --output "results/three_d_codebench/runs/single_turn/$TRACK/rollouts.jsonl"
```

The model receives one request with the published system prompt and either the description or four images.
The simple agent calls the model once with tools disabled. The verifier executes the final submitted Python in Blender.
The Gym model call contains the full multimodal input. Harbor’s verifier transcript uses the prepared text instruction.
Choose sampling and any model-specific reasoning options in the model overlay. Use the same offline scorers as for OpenCode.

The vendored image instruction and response extraction in `publisher_inputs.py` come from the Apache-2.0 code release.
https://github.com/gaoypeng/3dcodebench/blob/ed9b49432de0b9c0ef3cadcb242f121edfc5acb4/core/inputs.py
