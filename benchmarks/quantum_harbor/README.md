# Quantum-Harbor public release

This experimental benchmark covers all five runnable tasks in the [Quantum-Harbor release](https://github.com/GaugeForge/Quantum-Harbor/tree/1f03d78e959cf02469568250f61f9af88a53146f). The [paper](https://arxiv.org/abs/2609.17439) describes 49 QIQCBench tasks. The five available tasks cover molecular energy estimation, logical CNOT decoder calibration, ten-qubit Hamiltonian learning, a 60-qubit shadow surrogate and tunable-coupler CZ calibration.

Follow the [resources server setup](../../resources_servers/quantum_hamlearn/README.md) to install the pinned simulator and configure a model endpoint. Run these commands from the Gym root.

```bash
.venv/bin/gym eval prepare --benchmark quantum_harbor
.venv/bin/gym env validate quantum_harbor
.venv/bin/gym env test quantum_harbor
.venv/bin/gym eval run --benchmark quantum_harbor --model-type vllm_model \
    --num-repeats 1 --concurrency 1 --output results/quantum_harbor.jsonl
```

Preparation checks the five fixed evaluation rows in [example.jsonl](../../resources_servers/quantum_hamlearn/data/example.jsonl). The [MIT license](../../resources_servers/quantum_hamlearn/data/LICENSE) covers the upstream instructions. The Gym adapter uses Apache-2.0. The maintainer is [cmunley1](https://github.com/cmunley1).

The benchmark gives SimpleAgent 128 model steps and a single `qsim` function for experiments, polling, reading public files and submitting answers. Each episode has a private worker. The original verifier awards 1 for success and 0 for a rejected or missing submission. Exclude masked infrastructure failures and report the count of valid attempts. Higher `mean/reward` is better. Repeat trials to quantify variability from shot noise.

The agent has no shell or Python interpreter. This changes what it can compute compared with the paper's coding agents, so scores cannot be compared directly to its leaderboard. Keep these public examples out of training. The resources server README describes the separate Hamiltonian generator for RL.

`gym env test` runs offline controls on the analytic verifier. Use the simulator tests in the resources server README to check all five upstream graders. The benchmark remains experimental and the resources server remains unverified pending baseline runs and maintainer review.
