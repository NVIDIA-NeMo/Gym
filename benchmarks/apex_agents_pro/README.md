# APEX-Agents Pro on OpenSandbox

Runs the 100 tasks of the `mercor/apex-agents-pro` Harbor dataset with the leaderboard agent (archipelago's ReAct
Toolbelt, its system prompt and commit read from the dataset's `agents/react_toolbelt_harbor/agent.py`) in OpenSandbox
boxes, driven from one host. Each task gets a world box (the task's apps and the agent) and a verifier box (the task's
`tests/test.sh`). Model and judge calls go through 127.0.0.1 relays on the host and reach the boxes over the
`osb_tunnel` WebSocket, so both boxes stay deny-all and no key enters a box.

## Inputs

- `--dataset`: a local copy of the dataset.
- `--repo`, `--digests`: per-task images. `w-<id>` is the world image (the task's compose main and apps merged, the
  agent prebaked), `v-<id>` the task's tests image, one `name digest` pair per line. The image build scripts are not
  in this directory yet.
- `SANDBOX_REGISTRY`, `SANDBOX_REGISTRY_USER`, `SANDBOX_REGISTRY_TOKEN`: only when the images are private. The
  OpenSandbox domain and key come from the tree's `opensandbox.yaml` defaults.
- `--model-url`, `--model`, `--judge-url`, `--judge-model`: OpenAI-compatible endpoints. `--key-file` and
  `--judge-key-file` are read on the host only.

## Run

```bash
python benchmarks/apex_agents_pro/run.py --dataset DS --repo REGISTRY/apex-agents-pro --digests digests.txt \
  --model-url URL --model MODEL --merge '{"temperature": 1.0}' \
  --judge-url JUDGE_URL --judge-model JUDGE_MODEL --out out/pass1 --label pass1 --conc 32
python benchmarks/apex_agents_pro/score.py --dataset DS out/pass1 out/pass2
```

Defaults follow the leaderboard: 6 h agent wall clock (`--agent-timeout 21600`), 1000 steps, and the dataset's judge
(DeepSeek V4.1 Flash, low effort). `--merge` sets the model's request args.

## Masking and scoring

A row is masked, never scored, when the sandbox or model server failed, the agent ended on an upstream error, the
grader wrote no reward, or a judge ran out of its time budget. Rerun on the same `--out` to fill masked rows (scored
rows are skipped). `--regrade` reruns only the grader. `score.py` prints the leaderboard score (share of criteria met,
0 on a missed core criterion, mean over passes then tasks) with a task-bootstrap CI and lists every masked row.
