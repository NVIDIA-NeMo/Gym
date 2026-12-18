# Chartography resources server

Professional chart reading: one chart image and one question per row, graded against a golden answer by the
benchmark's own judge. Numeric parts of a golden answer carry an acceptable range, for example
`Head: 34.5 m (acceptable range 33.5 to 35.5 m)`. This is the answer format of the
[Chartography](https://github.com/surge-ai/chartography) benchmark (Surge AI): a response passes only when every
part of the golden answer is matched.

## Grading

Mirrors [Surge AI's own scorer](https://github.com/surge-ai/chartography/blob/3f1bf837232d3918c2cc35c6e2418c9e70d2a57b/src/chartography/scorer.py)
(`src/chartography/scorer.py`, see `scorer.py`):

- One judge call per response with the upstream prompt (`prompt_templates/judge.txt`, unchanged; a test checks
  its hash) and the upstream JSON schema: a `scores` array with one 0/1 entry per criterion, each with the
  extracted answer and a rationale. No temperature or token limit is set, as upstream.
- The judge sees the question, the golden answer and the response's final answer. It never sees the reasoning
  (separate `reasoning` items when the policy server runs with a reasoning parser) or the chart.
- Strict parsing (markdown fences stripped, schema validated, score coerced to Decimal) with up to
  `judge_max_attempts` attempts (default 5, upstream `MAX_RETRIES=4`). A criterion passes iff its score,
  rounded half-up to four decimals, is at least 1.
- The reward is 1 when every criterion passes, else 0: the benchmark metric, also reported as `all_pass`.
  The criteria are the entries the judge returns; nothing splits the golden answer into parts beforehand.

Every verify response also reports the per-criterion verdicts, the number of judge attempts and the judge's raw
output. A row without a question or golden answer is masked (`mask_sample`,
`failure_kind: chartography:invalid_reference`), since it cannot be measured.

**Grading path A** (the resources server observes it): the judge call and its parse run inside
`observe_llm_judge_grading`, and `record_parsed_judge_verdict()` marks the reply once it parses, so
`gym eval submit` binds each grade to the judge reply. A reply that does not parse and is asked again is marked
with `record_rejected_judge_reply()`, so a row that needed a parse retry still completes its one grading.

Two deliberate divergences from upstream, as in `gdp_pdf`:

- **An empty answer scores 0 without a judge call.** Upstream sends it to the judge, which scores it 0.
- **Unparseable judge output fails the row.** Upstream marks it "unscored"; here `JudgeError` routes the row to
  the failures sidecar, so it is excluded from the metrics rather than scored 0.

Smaller differences: the question, golden answer and response are stripped of surrounding whitespace before the
prompt is rendered; the three placeholders are filled in one pass, so placeholder text written by the policy is
never expanded; and a non-finite score, or one too large to round, counts as unparseable output and is retried.

The judge model is whatever you configure. The benchmark's leaderboard standard is Gemini 3.5 Flash with ten
runs per task.

## Data format

```json
{
  "responses_create_params": {"input": [{"role": "user", "content": [
    {"type": "input_text", "text": "<question>"},
    {"type": "input_image", "image_url": "data:image/png;base64,<chart>", "detail": "auto"}
  ]}]},
  "verifier_metadata": {
    "task_id": "<id>",
    "domain": "<subject-area slug, used for per-domain metrics>",
    "prompt": "<question>",
    "golden_answer": "<golden answer, one part per line>"
  }
}
```

`task_data.py` is the row schema: `task_id`, `prompt` and `golden_answer` are required; `domain` and the
benchmark's provenance fields (`domain_combined`, `source_type`, `source_url`, `chart_path`) are optional.

`data/example.jsonl` holds five synthetic charts drawn from known values (`make_example_data.py`; needs
matplotlib). The Chartography benchmark itself is not included and is for evaluation only.

## Judge

`configs/judge_model_openai.yaml` points at any OpenAI-compatible endpoint with JSON-schema structured output.
Set `judge_base_url`, `judge_api_key` and `judge_model_name` in `env.yaml`.

## Running

```bash
gym env test +entrypoint=resources_servers/chartography   # unit tests, judge mocked
gym env test chartography                                 # verifier fixture (tests/verifier_cases.jsonl)

gym env start --model-type openai_model \
  --config resources_servers/chartography/configs/chartography.yaml \
  --config resources_servers/chartography/configs/judge_model_openai.yaml

gym eval run --no-serve \
  --agent chartography_simple_agent \
  --input resources_servers/chartography/data/example.jsonl \
  --output results/example_rollouts.jsonl \
  --num-repeats 1
```

The policy model must accept image inputs.

## Settings and sessions

Three settings share this server and its grading:

| Setting | Config | Harness | Tools |
| --- | --- | --- | --- |
| No tools | `configs/chartography.yaml` | `simple_agent` | none |
| OpenCode | `configs/chartography_opencode.yaml` | `opencode_agent` in a sandbox lent by this server | OpenCode's own (`bash`, `read`, `glob`, `grep`, `write`, `edit`, `todowrite`) |
| Pi | `configs/chartography_pi.yaml` | `pi_agent` in a sandbox lent by this server | Pi's own |
| OpenCode, training | `configs/chartography_opencode_training.yaml` | as OpenCode, with the controls below | as OpenCode |

The server implements the session state hooks, so the base class serves `/seed_session` and `/close_session`.
In the no-tools setting a session holds nothing. With `sandbox_provider` set (the OpenCode setting), an episode's
seed starts a sandbox and returns its `sandbox_access` to the harness; a seed from an agent's own `/run` is refused
(422), since no harness would receive the sandbox. The sandbox reaches only `sandbox_model_server`
(`sandbox_network_access: model_only`). The OpenCode agent writes the chart, a prompt image, into the sandbox and
attaches it, so the model can open it with its tools.

`verify()` grades only the request, never the sandbox. It stops the sandbox before it calls the judge, and grades a
verify that has no seed (`allow_missing`), such as a retry after a judge failure. A verify after the episode's close is
masked as `session_lost`. A lending server runs with one worker (`num_workers: 1`), as `visual_coding_opencode` does:
several workers are not tested with lent sandboxes. The no-tools setting runs with any number. A run that does not
complete (any response status but `completed`: OpenCode's timeout, an output cap, a context limit, or a failed run that
the outcome policy still sends to verify) scores 0 without a judge call in the OpenCode setting
(`score_unfinished_as_zero: true`), as in `visual_coding_opencode`. The no-tools setting keeps upstream's behavior and
grades it on its last assistant message. A `failed` run whose agent outcome (`ng_agent_outcome`) is not a model
failure at the agent stage, such as an unreachable sandbox (`provider_unavailable`), is masked with that failure kind in
either setting: the infrastructure, not the model, ended it. A sandbox killed at its memory limit while the agent ran
(`provider_oom_killed`) is the model's failure at that stage (its commands filled the sandbox), so that run scores 0. A
model request that failed with a status another attempt could pass (408, 425, 429 or 5xx, such as an upstream rate
limit) is masked as `model_request_error`, as the live route retries it. An outcome that names no cause is masked as
`agent_run_error`. The sandbox image is `visual_coding_opencode`'s
(`resources_servers/visual_coding_opencode/sandbox_image`); `benchmarks/chartography_opencode/README.md` covers the run.

The training setting grades as the OpenCode setting, with the benchmark's own judge prompt, in the same sandbox image.
It writes the chart into the sandbox and changes the harness:

- OpenCode's system prompt is its own `default.txt` (the prompt the model sees in the OpenCode setting) without the three
  sentences that cap the answer's length (both "fewer than 4 lines" rules and "One word answers are best"), which conflict with
  questions that ask for a list, and with two lines added: the sandbox's Python libraries, and the chart's path;
- the chart's path: `sandbox_chart_path: /workspace/chart.png` writes the task's chart there at each seed (the image's
  own bytes, whatever their type), so the model opens a short path instead of the attachment's content-named one, with
  any harness the setting lends the sandbox to;
- `report_agent_sandbox_oom` and `raise_oom_score_adj`, so a memory kill takes OpenCode's processes and the rollout is
  verified, and scored 0, rather than ending the episode with an error.

A row's per-task reasoning effort (`metadata.chat_template_kwargs`) reaches every model call in either OpenCode setting:
`opencode_agent` applies it in place of its configured `reasoning_effort`, as the chat request's `reasoning_effort`. For a
model whose chat template reads the effort from `chat_template_kwargs`, set `reasoning_effort_to_chat_template_kwargs`
on the policy's vLLM model server so the effort reaches the template.

The benchmark keeps the OpenCode setting, whose prompt matches the published protocol.

### Pi

`configs/chartography_pi.yaml` adds Pi beside OpenCode, as `configs/multiharness.yaml` of `visual_coding_opencode`
does: `chartography_pi_agent` behind its own Environment Server, on the resources server, sandbox and judge of the
OpenCode setting, which it leaves unchanged apart from where the example rows are declared (below). A row runs under
Pi when its `agent_ref.name` is `chartography_pi_agent` (`--agent chartography_pi_agent`). The rows are otherwise the
same: the Pi agent also writes the chart into the sandbox and attaches it. Pi runs under OpenCode's limits: 1800 s per
task, a 131072-token context, 32768 output tokens per model call and no compaction.

- The lent sandbox reaches only the policy model, so it cannot download Pi. Use a sandbox image that also holds the Pi
  runtime, laid out with `responses_api_agents/pi_agent/install_pi_runtime.sh`, and set `sandbox_runtime_dir` of
  `chartography_pi_agent` to it. The config leaves the value unset (`???`), so a launch without it stops at start-up.
- Each Environment Server admits 64 episodes, so a run of both harnesses holds up to 128 sandboxes.
- With this config loaded, the example rows are declared on the resources server instead of on the OpenCode agent, so
  prepared rows run under either agent; without `--agent` they go to OpenCode.
- Do not blend this config with one that edits the stock `pi_agent` block, such as `benchmarks/hle/pi.yaml`: in either
  order, `chartography_pi_agent` takes HLE's Pi settings.

## Licensing

Code: Apache 2.0. Example data: Apache 2.0 (synthetic charts rendered by `make_example_data.py`).
