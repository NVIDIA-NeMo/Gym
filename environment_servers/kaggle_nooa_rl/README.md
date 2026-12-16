# Kaggle NOOA window RL environment server

Trains NOOA on long Kaggle-style episodes one window at a time. An episode is one NOOA run on one task. A window is
the policy calls between two changes of the task's submission file. Each window is graded and returned as its own
`/run` result while the episode keeps running.

The server owns the episode. It seeds the `kaggle_nooa_rl` resources session (which lends the task sandbox) and one
NOOA agent session, activates the agent once per window, grades each cut with the resources server, and computes the
window rewards. Config: [configs/kaggle_nooa_rl.yaml](configs/kaggle_nooa_rl.yaml).

## The window contract

A `/run` row is a Kaggle task row plus `window`:

```json
{"task_id": "titanic", "responses_create_params": {"input": "..."}, "window": {"episode": "ep-17", "after": 0}}
```

- `episode`: a stable key the trainer picks for the episode. All its model calls are captured under it.
- `after`: windows already taken. The reply is window `after + 1`. The first request (`after: 0`) starts the
  episode; later ones wait until their window is ready.
- `end: true`: stop the episode now. The reply holds its last window, marked final.

Requests are idempotent: the same `{episode, after}` always gets the same window, so a lost or timed-out request can be
sent again. A request after the final window, for an episode the server does not know (for example after a restart),
or with another task under the same key gets a terminal failure. The trainer then starts a new episode.

Each reply's `ng_window` says what to train:

- `capture_key` and `call_ids`: the window's policy calls in the episode's capture. Join the captured calls by
  these ids.
- `final`: the last window of the episode, with `end_reason` (`finished`, `end_requested`, `idle_timeout`,
  `agent_failed: ...` or `environment_error`).
- `masked`: the window has no reward (`mask_sample: true`). This happens after a grading outage or an agent failure,
  and for the final tail when an earlier window changed the file.

## Rewards

A window's reward is the change in file value, so an episode's rewards add up to value(final file) - value(start
file) (see `windows.py`). A file without credit is worth -0.2. A credited file is worth -0.2 plus its anchored score
above 0.05, capped at 3.0. The calls after the last file change form the final tail. It is masked if an earlier
window changed the file; an episode that never changed the file trains one window at reward 0. A rewrite with the same
predictions closes no window. `level_weight` adds a bonus for a long window that reaches a new best file (off by
default).

## How a window ends

The agent config sets `window_file: submission/submission.csv`. Before each policy call, the NOOA worker in the
sandbox checks that file. When it changed, the activation ends there and reports the calls since the last cut. The
next activation lets the worker go on. The first activation ends before the first policy call, so the start file is
graded. The server only trusts the resources server's grades, never the agent's report of the file.

## Limits

- Episodes live in this process: one worker only, and a restart forgets them.
- An episode no request asked for in `idle_timeout_seconds` is ended. Shutdown ends every episode and closes its
  sessions.
- `default_episode_timeout_seconds` bounds one window request, not the episode.

# Licensing information

Code: Apache 2.0

Dependencies:
- nemo_gym: Apache 2.0
