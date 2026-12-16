# Quantum-Harbor experiments and Hamiltonian learning

The `quantum_harbor` evaluation runs all five [published tasks](https://github.com/GaugeForge/Quantum-Harbor/tree/1f03d78e959cf02469568250f61f9af88a53146f/harbor_tasks) from [Evaluating Verified Autonomy in Quantum Engineering](https://arxiv.org/abs/2609.17439). The paper reports 49 tasks. The pinned release includes five runnable bundles. Keep these fixed instances out of RL training. A separate generator below creates fresh ten-qubit Hamiltonians for training and held-out tests.

| Released task | What the agent does | Example operation |
| --- | --- | --- |
| `adaptive_clustered_clbcs_h2o` | Choose pilot measurements, lock a production design and estimate molecular energy and uncertainty. | `run_pilot_measurements` |
| `logical_cnot_decoder_calibration` | Use detector records to calibrate memory and logical CNOT decoders. | `run_memory_experiment` |
| `time_budgeted_hamlearn_10q` | Fit 111 Hamiltonian coefficients under a 220 µs evolution budget. | `run_hamiltonian_probe_batch` |
| `time_budgeted_shadow_surrogate_60q` | Measure a 60-qubit circuit, seal the experiment and predict 1,770 correlations per challenge input. | `run_basis_shots` |
| `tunable_coupler_cz_netzero` | Characterize a pair of transmons and calibrate a net-zero controlled-Z pulse. | `run_flux_pulse` |

## Run all five

From the Gym root on Linux or macOS, install Gym and a separate Python environment for the pinned [MIT-licensed simulator](https://github.com/GaugeForge/Quantum-Harbor/blob/1f03d78e959cf02469568250f61f9af88a53146f/LICENSE). The worker executes trusted upstream simulator and verifier code. Use a clean checkout. Skip the clone if it already exists at this revision.

```bash
uv sync --frozen --python 3.13.14 --extra dev
git clone https://github.com/GaugeForge/Quantum-Harbor.git ../Quantum-Harbor
git -C ../Quantum-Harbor checkout --detach 1f03d78e959cf02469568250f61f9af88a53146f
export QUANTUM_HARBOR_ROOT="$(cd ../Quantum-Harbor && pwd)"
export QUANTUM_HARBOR_PYTHON="$PWD/../reference-venv/bin/python"
UV_PROJECT_ENVIRONMENT="$PWD/../reference-venv" uv sync --project "$QUANTUM_HARBOR_ROOT" --frozen --python 3.12
export PYTHONPATH="$QUANTUM_HARBOR_ROOT/src:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m resources_servers.quantum_hamlearn.prepare --release
```

The five public evaluation rows are committed in `data/example.jsonl`. Their user messages are the unmodified `harbor_tasks/<task>/instruction.md` files from the pinned release, copyright © 2026 The Quantum Harbor Authors, reproduced under the [MIT license](data/LICENSE). The preparation command regenerates these rows and verifies the task inventory. The fixed evaluation needs no deployment key.

Configure the model in `env.yaml`. For a local Ollama server with the OpenAI-compatible endpoint at port 12479, an example is

```yaml
policy_base_url: http://127.0.0.1:12479/v1
policy_api_key: local-ollama
policy_model_name: qwen3:4b-instruct
head_server:
  host: 127.0.0.1
  port: 17439
```

Run the benchmark once per task. Choose an unused output directory.

```bash
.venv/bin/gym eval run --benchmark quantum_harbor --model-type vllm_model \
  --output ../release-run/rollouts.jsonl --concurrency 1 --num-repeats 1
```

Each episode gets its own Python process, simulator and temporary directory. The model receives the original public instruction and one `qsim` tool that dispatches the task's MCP actions. For example, use `{"name":"list_tools","arguments":{}}` to list actions, `{"name":"list_tools","arguments":{"name":"get_job_result"}}` for a schema and `{"name":"get_job_result","arguments":{"job_id":"..."}}` to poll a job. Only an accepted `submit_final_answer` counts.

- `read_file` returns a page from public task materials, polled results or oversized tool replies. Continue with the supplied path and byte offset. `write_submission` supports partial UTF-8 JSON and returns its digest on the two tasks with a submission volume.
- The model has no shell, external network, Python interpreter or access to the verifier's filesystem. Large numerical submissions are difficult with this tool-only interface. Gym calls the upstream simulator in process inside the worker, then invokes the original task's `tests/test.sh` in a subprocess. This is a local simulation for a trusted Gym deployment. Process separation does not provide container isolation. Never give a model shell access to the worker host.
- Qsim records the measurement evidence. The 60-qubit task uses the upstream local startup commitment with separate verifier inputs so an idle run still has its required startup record. The original grader returns 0 for scientific failure or a missing answer and 1 for success. Missing or invalid verdicts and verifier failures are infrastructure failures. Exclude masked samples and report the valid count, per-task pass rates and failed attempts separately.
- The benchmark allows 128 model steps with up to five simultaneous Qsim workers per resources server process. Workers exit after an hour of inactivity. Gym's step limit, file interface and local execution differ from the paper's harness. Do not compare these scores directly to the leaderboard. The fixed inputs are public and may be memorized.

## Validate the integration

```bash
.venv/bin/python -m pytest -q -o addopts= resources_servers/quantum_hamlearn
```

The release tests use the paths exported above. They perform a real measurement and verify a missing answer on every task, exercise a torn submission and run a blind numerical solver on the published ten-qubit device. The solver sees public observations only. These are simulator controls. They do not measure model capability.

## Generate Hamiltonian training devices

| Dataset | Choices made by the agent | What the server does |
| --- | --- | --- |
| `full-*.jsonl` | Choose probe groups and times, then estimate up to 111 coefficients. | Simulate ten qubits with Qsim. Check the evidence and every coefficient. |
| `design-full-*.jsonl` | Choose one of five evolution times. | Run a balanced design and a fixed numerical estimator on the same generated devices. |
| `train.jsonl`, `eval.jsonl` | Choose which of 19 commuting terms to measure, for how long and with how many shots. | Use an analytic echo approximation with random visibility and dephasing. This variant works without Qsim. |

Generate rows and run the CPU training pilot. Keep the same private key for generation, server startup and training. A different key changes the devices. Store it separately from datasets and model inputs. Repeated actions on one keyed instance replay the same shot noise. Use different IDs to sample more devices.

```bash
export QUANTUM_HAMLEARN_KEY="$(openssl rand -hex 32)"
.venv/bin/python -m resources_servers.quantum_hamlearn.prepare
.venv/bin/python -m resources_servers.quantum_hamlearn.prepare --full --train 128 --eval 32
.venv/bin/python -m resources_servers.quantum_hamlearn.prepare --design --train 128 --eval 32
.venv/bin/python -m resources_servers.quantum_hamlearn.train --workers 3 --output ../policy-run
```

The timing pilot uses REINFORCE with leave-one-out rewards, four draws per device for 16 updates. The policy is five logits over 0.1, 0.25, 0.4, 0.5 and 0.6 µs. It calls the same Qsim and estimator code as the design tool in process. The estimator is fixed. The policy sees only scalar feedback. After training, the greedy policy, a uniformly sampled action and a fixed 0.6 µs setting are compared on 16 other devices. Identical evaluation actions share one simulated result. The output includes `policy.json`, `episodes.jsonl` and `summary.json`. This CPU run does not update a language model.

### Run a model on generated devices

Start Gym in the shell with the key and source paths configured.

```bash
.venv/bin/gym env validate --resources-server quantum_hamlearn --model-type vllm_model
.venv/bin/gym env start --resources-server quantum_hamlearn --model-type vllm_model
```

From a second terminal in the same Gym root, run one input file. For the design task substitute `design-full-eval.jsonl`. The analytic exercise uses `train.jsonl`. Use separate output paths for each run.

```bash
.venv/bin/gym eval run --no-serve --agent quantum_hamlearn_simple_agent \
  --input resources_servers/quantum_hamlearn/data/full-eval.jsonl \
  --output ../evaluation/rollouts.jsonl --limit 4 --num-repeats 1 --concurrency 1
```

The generated tasks use a 14-step limit and default to the analytic dataset. For training with the full or design variant select the corresponding `*-train.jsonl` and `*-eval.jsonl` paths in the dataset configuration. Generated device rows stay out of Git. The default analytic examples and the generated full and design examples use separate instance IDs.

### Generated task and reward contract

* The exact simulator uses a public dictionary of 30 local and 81 nearest-neighbor terms. Each instance has 18–30 active terms. Nonzero magnitudes in rad/µs are drawn from [0.16, 0.43] in training and [0.46, 0.60] in evaluation. The analytic variant uses at most 0.65 in evaluation. Splits test a change in coupling strength within one task family.
* The full task offers ten balanced groups of 36 product-state probes. A group measures signed contributions from both neighbors. The server charges evolution time per probe, fixes shots per probe per instance, and retains the complete shot evidence. All ten groups must be covered. The solver uses local five-site corrections and a noise-dependent sparsity threshold. The full prompt includes a feasible acquisition plan. The design-only prompt omits the suggestion. The two tools available in full sessions cannot call the design solver.
* The analytic variant assumes ideal isolation of one term at a time by echo. Its probability of +1 is `(1 + visibility * exp(-t/T2) * sin(omega*t)) / 2`. Time is charged per shot. Every reported term must have been measured. Unreported terms count as zero in both variants.
* The resources server grades the first accepted submission against the complete private vector. Reward is `1 / (1 + max(relative_L2/0.12, Linf/0.085))`. Passing requires both thresholds, equivalently reward ≥ 0.5 for valid submissions. A missing submission earns zero. An invalid action returns an error and consumes no budget. A lost session or internal simulator or verifier failure is masked. Verification reads the server's private ledger and the final committed answer. Offline reverification from model text alone is unsupported.
* The Gym adaptation uses synchronous grouped probes, positive counts, server-owned activity accounting and a sparse estimate map. The release task supports free-form probe rows and requires more submission fields. Its grading rules and reported results remain separate.

## Check the original fixed task

From the Gym root, in an independent Python 3.12 environment, run the authors' Qsim actions and standalone grader. These checks exercise asynchronous polling, artifact integrity and evidence verification without a Docker deployment.

```bash
../reference-venv/bin/python resources_servers/quantum_hamlearn/reference/check_release.py ../Quantum-Harbor
../reference-venv/bin/python resources_servers/quantum_hamlearn/reference/check_release.py ../Quantum-Harbor --blind
```

The first check includes a privileged known-answer control. The blind run fits public measurements only. The upstream simulator uses new shot noise each time. The upstream scorer's exit 3 without a verdict represents an infrastructure error during the missing-artifact test, which the check records as masked. No published hidden answer is used by the generated tasks.
