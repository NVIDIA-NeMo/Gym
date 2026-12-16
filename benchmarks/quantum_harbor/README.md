# Quantum-Harbor

Runs the five public tasks of the [Quantum-Harbor release](https://github.com/GaugeForge/Quantum-Harbor/tree/1f03d78e959cf02469568250f61f9af88a53146f) from QIQCBench ([paper](https://arxiv.org/abs/2609.17439)): molecular energy estimation, logical CNOT decoder calibration, ten-qubit Hamiltonian learning, a 60-qubit shadow surrogate and tunable-coupler CZ calibration. The agent gets 128 model steps and one `qsim` tool. Reward is 1 for an accepted answer and 0 otherwise. Higher `mean/reward` is better.

Set up the simulator and the model endpoint as in the [resources server README](../../resources_servers/quantum_hamlearn/README.md), then run from the Gym root:

```bash
.venv/bin/gym eval prepare --benchmark quantum_harbor
.venv/bin/gym eval run --benchmark quantum_harbor --model-type vllm_model \
    --num-repeats 1 --concurrency 1 --output results/quantum_harbor.jsonl
```

The task instructions are under the [MIT license](../../resources_servers/quantum_hamlearn/data/LICENSE) and the Gym adapter is Apache-2.0. The agent has no shell or Python, so scores are not comparable to the paper's leaderboard. Keep these examples out of training. Maintainer: [cmunley1](https://github.com/cmunley1).
