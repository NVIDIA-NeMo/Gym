# Reasoning Gym Resources Server

Integration of reasoning gym: https://github.com/open-thought/reasoning-gym

From reasoning gym's readme, "It currently provides more than 100 tasks over many domains, including but not limited to algebra, arithmetic, computation, cognition, geometry, graph theory, logic, and many common games."

# Dataset prep

**Single task:**
```bash
python scripts/create_dataset.py \
    --task knights_knaves \
    --size 500 \
    --seed 42 \
    --output data/train_knights_knaves.jsonl
```

**Multiple tasks (composite):**
```bash
python scripts/create_dataset.py \
    --tasks knights_knaves,syllogism,leg_counting \
    --size 1000 \
    --output data/train_composite.jsonl
```

**All tasks in a category:**
```bash
python scripts/create_dataset.py \
    --category logic \
    --size 1000 \
    --output data/train_logic.jsonl
```


**All tasks in all categories:**
```bash
python scripts/create_dataset.py \
    --all-tasks \
    --size 1000 \
    --output data/train_all.jsonl
```


**With custom config:**
```bash
python scripts/create_dataset.py \
    --task knights_knaves \
    --size 500 \
    --config '{"n_people": 3, "depth_constraint": 3}' \
    --output data/train_hard.jsonl
```

# Scoring limits

reasoning_gym's scorers for nine tasks run the answer as Python. This server gives four of them `ast.literal_eval`
instead of `eval`, and lets the other five (countdown, puzzle24, polynomial_multiplication, simple_integration and
intermediate_integration) see only arithmetic; any other answer gets the task's no-answer score. The server scores an
answer itself when parsing it is cheap: a countdown or puzzle24 answer of at most 256 characters of integers, `+ - * /`
and parentheses, or a polynomial_multiplication answer of that kind that may also raise one-letter names sympy does
not bind (not `E`, `I`, `N`, `O`, `Q` or `S`) to integers up to 64, when the row's reference answer fits that rule
too. Every other answer to these five tasks is scored in a forked child, bounded by these settings:

| Setting | Default | Meaning |
|---|---|---|
| `scorer_timeout_seconds` | `10.0` | CPU time a child may use, rounded up, plus 1 s (Linux). A child that gets too little CPU to use it is stopped after five times this on the wall clock. At 0.4 s or less that backstop comes first, so children are judged by wall time. |
| `scorer_memory_limit_mb` | `512` | Heap and private memory a child may add (Linux `RLIMIT_DATA`; before Linux 4.7 it limits only brk memory). `null` removes the cap. |
| `scorer_max_concurrency` | `32` | Children per server process. Lower it on a host with few cores. |

When an answer's child gives no score, because it reached a limit or died, a fresh child with the same limits scores
the row's reference answer. If the reference scores 1.0, the answer gets the no-answer score, or 1.0 if it is the
reference string itself; otherwise the sample is masked (`mask_sample: true`). So a sample is masked only when its
reference is missing or does not score 1.0 within the limits, or when the answer's child was stopped from outside
(SIGTERM, SIGHUP or SIGQUIT), which masks without the check.

A child reaches the wall-clock backstop only if it is stuck, for example on a lock it inherited at fork, or gets under
c / (5 × `scorer_timeout_seconds`) of a core, where c is the CPU time it needs, at most its CPU limit. With every slot
busy, each child gets about cores / slots of a core, counting the slots of every worker (`num_workers`). Gold answers
need at most about 2 s of CPU, so at the default timeout they reach the backstop only below 0.04 of a core, as with 32
slots on one core. Slow answers run until the 11 s CPU limit, so a stream of them can reach it from about 4 slots per
core: with the default 32 slots, some do on 8 cores and all do on 4, each logging a warning. At the default timeout,
about 3 slots per core or fewer avoids that, so a child that is not stuck is judged by CPU time alone; slow answers
then use their full CPU limit, so a flood takes longer to clear. An answer whose child reaches the backstop gets the
no-answer score once its reference scores 1.0, even if it was correct.

The guard covers the model's answer. The other fields of a `/verify` request are dataset data: the server parses some
of them, such as the reference answer and the integrand of an integration task, without the guard.

# Rollout collection

## Start a vllm server

```bash
pip install -U "vllm>=0.12.0"
 
wget https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/resolve/main/nano_v3_reasoning_parser.py
 
vllm serve nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 \
 --max-num-seqs 8 \
  --tensor-parallel-size 1 \
  --max-model-len 262144 \
  --port 10240 \
  --trust-remote-code \
  --tool-call-parser qwen3_coder \
  --reasoning-parser-plugin nano_v3_reasoning_parser.py \
  --reasoning-parser nano_v3
```

## Create env.yaml:


```
policy_base_url: http://localhost:10240/v1
policy_api_key: EMPTY
policy_model_name: nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16
```

## Launch nemo gym servers

```bash
gym env start \
    --resources-server reasoning_gym \
    --model-type vllm_model
```

## Collect rollouts

```bash
gym eval run --no-serve \
    --agent reasoning_gym_simple_agent \
    --input resources_servers/reasoning_gym/data/example.jsonl \
    --output results/reasoning_gym_rollouts.jsonl \
    --limit 5
```