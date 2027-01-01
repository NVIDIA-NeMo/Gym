# ClusterGym

The model looks after a simulated cluster of 8 GPU machines for 48 simulated hours and has 40 tool calls to do it. Jobs
slow down and crash, and the model has to find out which machine, network link or data loader is to blame, or whether
it is better to leave things alone. The reward is the useful work the cluster did, from 0 to 1.

The simulator, its rules text and its reward come from the `clustergym` package (ClusterGym, benchmark version 2). This
environment only connects them to NeMo Gym. The server, the tools and the scoring are described in
[`resources_servers/clustergym`](../../resources_servers/clustergym/README.md).

No language model has been trained on this environment.

## Data

`data/example.jsonl` has 24 tasks from ClusterGym's train split: positions 0 to 7 of each level, with the ids `easy-0`
to `hard-7`. A row holds the level, the position, and the system prompt, first message and tools that ClusterGym gives a
model. It holds no seed, fault or score. To write the file again, for example after a change of the package version:

```bash
uv sync --project resources_servers/clustergym
PYTHONPATH=. resources_servers/clustergym/.venv/bin/python environments/clustergym/prepare.py
```

## Run

Start the servers in one terminal:

```bash
gym env start --environment clustergym --model-type openai_model \
    --model <model> --model-url <base URL> '+policy_api_key=${oc.env:OPENAI_API_KEY}'
```

Play one game in a second terminal:

```bash
gym eval run --no-serve --agent clustergym_agent \
    --input environments/clustergym/data/example.jsonl --task-ids easy-0 \
    --output results/clustergym_rollouts.jsonl
```

Leave out `--task-ids` to play all 24 games.

## Agent

The environment uses `simple_agent`. It counts model replies, not tool calls. Its `max_steps` is 40, the number of calls
in a game, which never ends a game early because a reply that goes on with the game makes at least one call. After the
last call, or at hour 48, the server asks the agent to stop.

Two things differ from ClusterGym's own loop:

- A reply without a tool call ends the model's part at once. ClusterGym reminds the model once first, and the rules text
  says so.
- `simple_agent` answers a call whose arguments are not valid JSON itself, so that call costs nothing. In ClusterGym it
  costs a call and a minute.
