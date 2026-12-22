# btf_forecast Environment Server

Runs a Bench to the Future (BTF) question the way `futuresearch-btf`'s reference agent
(`futuresearch_btf.agent.run_question`) does. [`benchmarks/btf3_open`](../../benchmarks/btf3_open/README.md) uses it.

It is [`single_agent_turn_legacy`](../single_agent_turn_legacy/README.md), which takes a benchmark's flat rows, with
the reference agent's turn rule in place of `single_agent_turn`'s step loop. It drives the stock `simple_agent` one
step per activation, where a step is one model call and the tool calls it makes. Seeding, verification and cleanup
are `single_agent_turn`'s.

## Turn rule

| Field | Meaning |
|---|---|
| `max_turns` | The turn limit (the reference agent's `max_turns`, 30 by default) |
| `final_attempts` | Turns after the last one in which the model may still submit (its `FINAL_ATTEMPTS`, 2) |
| `nudge` | The user message after a turn without a tool call (its `NUDGE`, or `NUDGE_CLOSED_BOOK` for a closed-book run) |
| `last_turn_message` | The user message before the last turn (its `LAST_TURN`) |
| `research_end_path` | The Resources Server route posted before the last turn, after which the research tools refuse (default `/end_research`) |

`max_episode_steps` must equal `max_turns + final_attempts`, and `end_on_task_state` must be true. The episode:

1. Before turn `max_turns` it posts `research_end_path` and adds `last_turn_message`.
2. A turn without a tool call gets `nudge`, or `last_turn_message` from the last turn on, and the episode goes on.
3. After each turn with a tool call, it reads the Resources Server's `GET /task_state` and ends the episode once a
   forecast has been accepted.
4. Without an accepted forecast after `max_turns + final_attempts` turns, the response records
   `ng_termination_reason: max_episode_steps`. The Resources Server scores that as a failed question.

The response carries every turn's output and the summed usage. Its metadata gives the turns (`btf_turns`) and the user
messages this server added, each with the number of output items before it (`btf_injected_messages`).

## Evaluation only

BTF's licence forbids training on its questions, so the server refuses to start when the run's token capture covers
the policy agent.

## Coupling

The class replaces `single_agent_turn`'s private `_run_steps`, and calls its `_activate_agent` and `_task_ended`. The
tests in `tests/test_app.py` pin the behaviour: a nudge, the last turn, the stop at an accepted forecast and the turn
limit.
