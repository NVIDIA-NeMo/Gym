# Quantum-Harbor and Hamiltonian learning

Runs the five public tasks of [Quantum-Harbor](https://github.com/GaugeForge/Quantum-Harbor/tree/1f03d78e959cf02469568250f61f9af88a53146f), from the QIQCBench paper [Evaluating Verified Autonomy in Quantum Engineering](https://arxiv.org/abs/2609.17439), and generates fresh ten-qubit Hamiltonian-learning tasks for RL training.

| Task | What the agent does |
| --- | --- |
| `adaptive_clustered_clbcs_h2o` | Choose pilot measurements, lock a production design and estimate molecular energy and uncertainty. |
| `logical_cnot_decoder_calibration` | Use detector records to calibrate memory and logical CNOT decoders. |
| `time_budgeted_hamlearn_10q` | Fit 111 Hamiltonian coefficients under a 220 µs evolution budget. |
| `time_budgeted_shadow_surrogate_60q` | Measure a 60-qubit circuit and predict 1,770 correlations per challenge input. |
| `tunable_coupler_cz_netzero` | Characterize a pair of transmons and calibrate a net-zero controlled-Z pulse. |

The model gets the original task instruction and one `qsim` tool that calls the task's simulator actions (`{"name":"list_tools","arguments":{}}` lists them). It has no shell or Python. Only an accepted `submit_final_answer` counts: 1 for success, 0 for a failed or missing answer. Simulator and verifier failures are masked.

The five rows in `data/example.jsonl` are the unmodified `harbor_tasks/<task>/instruction.md` files from the pinned release, copyright © 2026 The Quantum Harbor Authors, reproduced under the [MIT license](data/LICENSE). Keep them out of training.

## Setup

From the Gym root, install Gym and a separate environment for the pinned simulator:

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

Set the model in `env.yaml`, for example a local OpenAI-compatible server:

```yaml
policy_base_url: http://127.0.0.1:12479/v1
policy_api_key: local-ollama
policy_model_name: qwen3:4b-instruct
head_server:
  host: 127.0.0.1
  port: 17439
```

The worker runs the upstream simulator and verifier in a local process, not a container. Never give a model shell access to the worker host.

## Run the five tasks

```bash
.venv/bin/gym eval run --benchmark quantum_harbor --model-type vllm_model \
  --output ../release-run/rollouts.jsonl --concurrency 1 --num-repeats 1
```

## Generate training tasks

| Dataset | What the agent chooses |
| --- | --- |
| `full-*.jsonl` | Probe groups and times, then estimates of up to 111 coefficients (Qsim simulation). |
| `design-full-*.jsonl` | One of five evolution times for a fixed estimator. |
| `train.jsonl`, `eval.jsonl` | Which of 19 terms to measure, for how long and with how many shots (analytic, no Qsim). |

Use the same key for generation, serving and training. A different key gives different devices.

```bash
export QUANTUM_HAMLEARN_KEY="$(openssl rand -hex 32)"
.venv/bin/python -m resources_servers.quantum_hamlearn.prepare
.venv/bin/python -m resources_servers.quantum_hamlearn.prepare --full --train 128 --eval 32
.venv/bin/python -m resources_servers.quantum_hamlearn.prepare --design --train 128 --eval 32
```

Reward is `1 / (1 + max(relative_L2/0.12, Linf/0.085))` on the first accepted submission, and 0 for a missing one. Train and eval splits differ in coupling strength.

To run a model on generated tasks, start the server, then run an input file from a second terminal:

```bash
.venv/bin/gym env start --resources-server quantum_hamlearn --model-type vllm_model
.venv/bin/gym eval run --no-serve --agent quantum_hamlearn_simple_agent \
  --input resources_servers/quantum_hamlearn/data/full-eval.jsonl \
  --output ../evaluation/rollouts.jsonl --limit 4 --num-repeats 1 --concurrency 1
```
