# btf_forecast Environment Server

Runs a Bench to the Future (BTF) question the way `futuresearch-btf`'s reference agent
(`futuresearch_btf.agent.run_question`) does. [`benchmarks/btf3_open`](../../benchmarks/btf3_open/README.md) uses it.

It is [`single_agent_turn_legacy`](../single_agent_turn_legacy/README.md), which takes a benchmark's flat rows, with
the reference agent's turn rule in place of `single_agent_turn`'s step loop. It drives the stock `simple_agent` one
turn per activation, where a turn is one model call and the tool calls it makes. Seeding, verification and cleanup
are `single_agent_turn`'s.

## Turn rule

| Field | Meaning |
|---|---|
| `max_turns` | The turn limit (the reference agent's `max_turns`). Required; `btf3_open` sets 30 |
| `final_attempts` | Turns after the last one in which the model may still submit (its `FINAL_ATTEMPTS`; `btf3_open` sets 2) |
| `nudge` | The user message after a turn without a tool call (its `NUDGE`, or `NUDGE_CLOSED_BOOK` for a closed-book run) |
| `last_turn_message` | The user message before the last turn (its `LAST_TURN`) |
| `end_research_path` | The Resources Server route posted before the last turn, after which the research tools refuse (default `/episode/end_research`) |

`max_episode_steps` must equal `max_turns + final_attempts`, and `end_on_task_state` must be true. The episode:

1. Before turn `max_turns` it posts `end_research_path` and adds `last_turn_message`.
2. A turn without a tool call gets `nudge`, or `last_turn_message` from the last turn on, and the episode goes on.
3. A turn the model server cut off has tool calls the agent did not run. Each gets an output before the next turn:
   - upstream's message for arguments that are not JSON, when its arguments are cut off;
   - otherwise a "cut off" refusal.
4. After each turn with a tool call, it reads the Resources Server's `GET /task_state` and ends the episode once a
   forecast has been accepted. A failed read after the last turn is logged and does not fail the episode.
5. A session the Resources Server no longer holds (a 404 `session_lost`, as after a restart), at the task-state read
   or at `end_research_path`, ends the episode. The response records `btf_session_lost: "true"` in its metadata, and
   the Resources Server's `/verify` masks the episode unless a forecast was already accepted. `single_agent_turn`'s
   own reader reports a lost session as a finished task, so this server reads the task state itself. A session lost
   before the first turn fails the episode as a retryable `session_lost` failure.
6. Without an accepted forecast after `max_turns + final_attempts` turns, the response records
   `ng_termination_reason: max_episode_steps`. The Resources Server scores a question with no accepted forecast as
   reward 0.

The response's output is the conversation after the row's input, in the order the model saw it: every turn's items,
and the user messages this server added (nudges and the last-turn message). The usage is summed over the turns, and
`btf_turns` in the metadata gives the number of turns.

Each activation names a step limit one past the turns allowed, so the agent treats every turn as one its caller
drives. This server records the turn limit itself, once.

An interrupted episode starts over with new sessions (`checkpoint_mode_in_effect` is `restart_only`).

## Evaluation only

BTF's licence forbids training on its questions. The server refuses to start when the run would record the policy's
tokens for training:
- token capture covers the policy agent (`token_capture_enabled_for_agent`);
- the policy model server sets `return_token_id_information`.

This is a best-effort check of the configuration.

## Coupling

The class replaces `single_agent_turn`'s private `_run_steps`, calls its `_activate_agent`, and uses its
`_names_lost_session`. The tests in `tests/test_app.py` drive the turn rule with scripted agent replies and
stub servers; they do not run `simple_agent` itself. A public per-step hook in `single_agent_turn` would remove this
coupling.
