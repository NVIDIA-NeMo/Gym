#!/usr/bin/env python3
# Copyright (c) 2026 Domyn. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""[CUSTOM-SWE-AGENT-DEADLINE 2026-12-11] Stop the agent at a wall-clock deadline and keep its patch.

swe_agents runs OpenHands under `timeout swebench_agent_timeout`. When that fires, the whole
process is killed before complete_runtime() extracts the git patch and before output.jsonl
is written, so the episode had no patch to grade and was masked from training. Masking
rewards running out the clock: an episode heading for reward 0 (e.g. long, aimless
generations) left the loss instead of being trained as 0. harbor_agent grades what the agent
left after its own agent timeout (AgentTimeoutError); this does the same for SWE.

[CUSTOM-SWE-AGENT-BUDGET 2026-12-14] The deadline is the agent's own budget, counted from when
run_controller starts: swe_agents exports NEMO_GYM_AGENT_BUDGET_SECONDS. A deadline counted from
the script start, as before, let slow runtime setup (runtime connect, initialize_runtime,
SWE-smith's history repack) eat the agent's time, and the cut-short episode was graded as if
the agent had used it. NEMO_GYM_AGENT_DEADLINE (epoch seconds, grace seconds before the hard
`timeout`) caps it, so that the patch is still extracted. If the cap is what stops the agent,
setup ran past the allowance swe_agents left for it: the error recorded is
AGENT_SETUP_OVERRUN_ERROR ("setup_overrun", masked) instead of AGENT_DEADLINE_ERROR
("wall_clock_timeout", graded).

At the deadline, a thread adds ChangeAgentStateAction(STOPPED) to the runtime's event stream
every few seconds until run_controller returns. That is how the OpenHands UI stops an agent:
the controller sets STOPPED, run_agent_until_done returns, and asyncio.run cancels a model call
still in flight (an aiohttp request through NemoGymClient). Then process_instance goes on as
after a normal finish: complete_runtime() interrupts any command still running in the tmux
pane and extracts the git patch, and output.jsonl is written with the error above. The STOPPED
event is re-sent in case the first one is lost.

The state (when the agent started, its deadline, whether that is the cap, when it was stopped)
goes to NEMO_GYM_AGENT_DEADLINE_STATE_FPATH, which swe_agents reads even when the hard timeout
killed the run before output.jsonl was written: a hard kill the soft deadline never preceded,
or one after a stop at the cap, is masked.

Without the variables nothing changes. Only touches evaluation/benchmarks/swe_bench/run_infer.py
(not openhands/), so no image rebuild is needed. Idempotent: skipped once the file carries the
marker. A file patched by an earlier version is reverted to the original text first.
"""

import re
import sys
from pathlib import Path


MARKER = "CUSTOM-SWE-AGENT-DEADLINE 2026-12-14"
TAG = "[patch_openhands_agent_deadline]"
# The errors run_infer.py records for an agent stopped at its deadline; swe_agents'
# _classify_agent_error matches the "NemoGymAgentDeadline" and "NemoGymAgentSetupOverrun" prefixes.
AGENT_DEADLINE_ERROR_TEXT = "NemoGymAgentDeadline: the agent was stopped at its wall-clock deadline"
AGENT_SETUP_OVERRUN_ERROR_TEXT = (
    "NemoGymAgentSetupOverrun: runtime setup ran past its allowance and the agent was stopped "
    "before its budget was used up"
)

HELPER_ANCHOR = "def process_instance(\n"

HELPER = f'''# [{MARKER}] see swe_agents' setup_scripts/patch_openhands_agent_deadline.py.
AGENT_DEADLINE_ERROR = {AGENT_DEADLINE_ERROR_TEXT!r}
AGENT_SETUP_OVERRUN_ERROR = {AGENT_SETUP_OVERRUN_ERROR_TEXT!r}


class _AgentDeadline:
    """Sends STOPPED to the agent once its wall-clock budget is spent, until stop().

    The budget (NEMO_GYM_AGENT_BUDGET_SECONDS) counts from now, as the agent starts, and is
    capped at NEMO_GYM_AGENT_DEADLINE (epoch seconds). `capped`: the cap comes first, so the
    agent is stopped before its budget is used up. The state is written to
    NEMO_GYM_AGENT_DEADLINE_STATE_FPATH, if set.
    """

    RESEND_SECONDS = 5.0

    def __init__(self, runtime: Runtime) -> None:
        import threading

        self._runtime = runtime
        self._done = threading.Event()
        self.reached = False
        self.capped = False
        self._state_fpath = os.environ.get('NEMO_GYM_AGENT_DEADLINE_STATE_FPATH')
        started_at = time.time()
        budget = os.environ.get('NEMO_GYM_AGENT_BUDGET_SECONDS')
        cap = os.environ.get('NEMO_GYM_AGENT_DEADLINE')
        budget_end = started_at + float(budget) if budget else None
        cap = float(cap) if cap else None
        if cap is not None and (budget_end is None or cap < budget_end):
            self._deadline = cap
            self.capped = budget_end is not None
        else:
            self._deadline = budget_end
        self._state = {{
            'agent_started_at': started_at,
            'deadline': self._deadline,
            'capped': self.capped,
            'stopped_at': None,
        }}
        self._thread = threading.Thread(target=self._run, daemon=True)
        if self._deadline is not None:
            self._write_state()
            self._thread.start()

    def _write_state(self) -> None:
        if not self._state_fpath:
            return
        import json

        tmp_fpath = f'{{self._state_fpath}}.{{os.getpid()}}.tmp'
        try:
            with open(tmp_fpath, 'w') as f:
                json.dump(self._state, f)
            os.replace(tmp_fpath, self._state_fpath)
        except OSError as e:
            logger.warning(f'Could not write the agent deadline state: {{e}}')

    def _run(self) -> None:
        from openhands.core.schema import AgentState
        from openhands.events import EventSource
        from openhands.events.action import ChangeAgentStateAction

        if self._done.wait(max(0.0, self._deadline - time.time())):
            return
        self.reached = True
        self._state['stopped_at'] = time.time()
        self._write_state()
        logger.warning('Agent wall-clock deadline reached: stopping the agent to extract its patch.')
        while not self._done.is_set():
            try:
                self._runtime.event_stream.add_event(
                    ChangeAgentStateAction(AgentState.STOPPED), EventSource.ENVIRONMENT
                )
            except Exception as e:  # noqa: BLE001 -- keep trying until run_controller returns
                logger.warning(f'Could not send STOPPED at the deadline: {{e}}')
            self._done.wait(self.RESEND_SECONDS)

    def stop(self) -> None:
        self._done.set()
        # So that `reached` is final when process_instance reads it.
        if self._thread.is_alive():
            self._thread.join(2 * self.RESEND_SECONDS)


'''

OLD_RUN = """        state: State | None = asyncio.run(
            run_controller(
                config=config,
                initial_user_action=message_action,
                runtime=runtime,
                fake_user_response_fn=AGENT_CLS_TO_FAKE_USER_RESPONSE_FN[
                    metadata.agent_class
                ],
                replay_events=replay_events,
            )
        )
        end_time = time.perf_counter()
        print(f"run controller: {end_time - start_time} seconds", flush = True)
"""

NEW_RUN = f"""        # [{MARKER}] Stop the agent once its budget is spent, so that
        # complete_runtime() below still extracts its patch.
        agent_deadline = _AgentDeadline(runtime)
        try:
            state: State | None = asyncio.run(
                run_controller(
                    config=config,
                    initial_user_action=message_action,
                    runtime=runtime,
                    fake_user_response_fn=AGENT_CLS_TO_FAKE_USER_RESPONSE_FN[
                        metadata.agent_class
                    ],
                    replay_events=replay_events,
                )
            )
        finally:
            agent_deadline.stop()
        if agent_deadline.reached and state is not None:
            state.last_error = (
                AGENT_SETUP_OVERRUN_ERROR if agent_deadline.capped else AGENT_DEADLINE_ERROR
            )
        end_time = time.perf_counter()
        print(f"run controller: {{end_time - start_time}} seconds", flush = True)
"""

# What any version of this patch inserted, found by the lines each version starts and ends its
# blocks with (keep them in later versions): the helper, up to process_instance, and the
# run_controller block, up to the "run controller" print.
_ANY_VERSION_MARKER = re.compile(r"CUSTOM-SWE-AGENT-DEADLINE \d{4}-\d{2}-\d{2}")
_ANY_VERSION_HELPER = re.compile(
    r"^# \[CUSTOM-SWE-AGENT-DEADLINE [0-9-]+\] see swe_agents' .*?(?=^def process_instance\(\n)", re.S | re.M
)
_ANY_VERSION_RUN = re.compile(
    r"^        # \[CUSTOM-SWE-AGENT-DEADLINE [0-9-]+\] Stop the agent .*?"
    r'^        print\(f"run controller: \{end_time - start_time\} seconds", flush = True\)\n',
    re.S | re.M,
)


def _revert_earlier_version(text: str) -> str:
    """run_infer.py as it was before an earlier version of this patch. Raises ValueError."""
    for name, pattern in (("helper", _ANY_VERSION_HELPER), ("run_controller block", _ANY_VERSION_RUN)):
        found = len(pattern.findall(text))
        if found != 1:
            raise ValueError(f"cannot revert an earlier version: expected one patched {name}, found {found}")
    text = _ANY_VERSION_HELPER.sub("", text, count=1)
    return _ANY_VERSION_RUN.sub(lambda _: OLD_RUN, text, count=1)


def patch_text(text: str) -> str:
    """The patched run_infer.py. Raises ValueError if an anchor is missing or not unique."""
    if _ANY_VERSION_MARKER.search(text):
        text = _revert_earlier_version(text)
    for name, anchor in (("process_instance definition", HELPER_ANCHOR), ("run_controller call", OLD_RUN)):
        if text.count(anchor) != 1:
            raise ValueError(f"expected exactly one {name}, found {text.count(anchor)}")
    text = text.replace(HELPER_ANCHOR, HELPER + HELPER_ANCHOR, 1)
    return text.replace(OLD_RUN, NEW_RUN, 1)


def patch_file(path: Path) -> bool:
    text = path.read_text()
    if MARKER in text:
        print(f"{TAG} {path} already patched, skipping.")
        return True
    earlier = _ANY_VERSION_MARKER.search(text)
    try:
        patched = patch_text(text)
    except ValueError as e:
        print(f"{TAG} ERROR: {e} in {path}.", file=sys.stderr)
        return False
    path.write_text(patched)
    print(f"{TAG} {'Upgraded ' + earlier.group(0) + ' in' if earlier else 'Patched'} {path}.")
    return True


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: patch_openhands_agent_deadline.py <path-to-openhands-dir>", file=sys.stderr)
        sys.exit(1)

    target = Path(sys.argv[1]) / "evaluation" / "benchmarks" / "swe_bench" / "run_infer.py"
    if not target.is_file():
        print(f"{TAG} ERROR: {target} does not exist.", file=sys.stderr)
        sys.exit(1)

    if not patch_file(target):
        sys.exit(1)


if __name__ == "__main__":
    main()
