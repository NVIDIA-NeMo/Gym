# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import ast
import asyncio
import inspect
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.agents.terminus_2.tmux_session import TmuxSession
from harbor.llms.base import ContextLengthExceededError

from responses_api_agents.harbor_agent.custom_agents.llms.nemo_gym_llm import NemoGymLLM
from responses_api_agents.harbor_agent.custom_agents.terminus_2_nemo_gym import (
    Terminus2NemoGym,
    _owner,
    _RedactingTmuxSession,
    host_path_prefixes,
    redact_identity,
)


def test_attach_routed_experts_matches_by_rollout_details_not_call_order():
    llm = NemoGymLLM(model_name="test-model", api_base="http://localhost:8000/v1")
    unmatched_route = [[[1]]]
    matched_route = [[[2]]]
    llm._store_routed_experts_for_rollout_details([1], [10], [-0.1], unmatched_route)
    llm._store_routed_experts_for_rollout_details([2], [20], [-0.2], matched_route)

    metrics = SimpleNamespace(
        prompt_token_ids=[2],
        completion_token_ids=[20],
        logprobs=[-0.2],
        extra=None,
    )

    agent = Terminus2NemoGym.__new__(Terminus2NemoGym)
    agent._llm = llm
    agent._trajectory_steps = [
        SimpleNamespace(source="agent", metrics=metrics),
    ]
    agent._dump_trajectory = MagicMock()

    Terminus2NemoGym._attach_routed_experts_to_trajectory(agent)

    assert metrics.extra == {"routed_experts": matched_route}
    agent._dump_trajectory.assert_called_once()


def test_attach_routed_experts_skips_steps_without_rollout_details():
    llm = NemoGymLLM(model_name="test-model", api_base="http://localhost:8000/v1")
    llm._store_routed_experts_for_rollout_details([1], [10], [-0.1], [[[1]]])

    metrics = SimpleNamespace(extra={})

    agent = Terminus2NemoGym.__new__(Terminus2NemoGym)
    agent._llm = llm
    agent._trajectory_steps = [
        SimpleNamespace(source="agent", metrics=None),
        SimpleNamespace(source="agent", metrics=metrics),
    ]
    agent._dump_trajectory = MagicMock()

    Terminus2NemoGym._attach_routed_experts_to_trajectory(agent)

    assert metrics.extra == {}
    agent._dump_trajectory.assert_not_called()


# A container's mount table: binds from Lustre (shown relative to the filesystem root), from a
# per-user node-local bind, and from a path with a space.
_CONTAINER_MOUNTINFO = (
    "800 790 0:50 / / ro - squashfs /dev/loop1 ro\n"
    "812 790 0:52 /fast/PROJ/jdoe/harbor_scratch/1/singularity_scratch_x/scratch/app /app rw - lustre l rw\n"
    "813 790 253:2 /tmp/jdoe/staging_x /staging rw - xfs /dev/local rw\n"
    "814 790 253:3 /my\\040disk/x/jdoe/y /logs/agent rw - xfs /dev/other rw\n"
)


def test_host_path_prefixes_from_container_mount_table():
    """Every path in the table gives its prefix up to the user, escaped and decoded."""
    assert host_path_prefixes(_CONTAINER_MOUNTINFO, ["jdoe"]) == {
        "/fast/PROJ/jdoe": "/fast/PROJ/user",
        "/tmp/jdoe": "/tmp/user",
        "/my\\040disk/x/jdoe": "/my\\040disk/x/user",
        "/my disk/x/jdoe": "/my disk/x/user",
    }


def test_host_path_prefixes_skip_first_component_and_neutral_users():
    """/<user> alone is never a prefix: with a user like `app` it would match /app."""
    assert host_path_prefixes("1 0 0:1 /srv/data /app rw - xfs /dev/x rw", ["app"]) == {}
    assert host_path_prefixes("1 0 0:1 /x/root/y /z rw", ["root"]) == {}
    assert host_path_prefixes(_CONTAINER_MOUNTINFO, [None]) == {}


def test_redact_identity_mount_table():
    """The host side of the binds (mountinfo, findmnt) shows the container's user, not the cluster one."""
    prefixes = host_path_prefixes(_CONTAINER_MOUNTINFO, ["jdoe"])
    findmnt = "|-/app lscratch[/fast/PROJ/jdoe/harbor_scratch/1/singularity_scratch_x/scratch/app]\n"
    text = _CONTAINER_MOUNTINFO + findmnt
    assert redact_identity(text, prefixes, "node0001") == text.replace("/jdoe/", "/user/")


def test_redact_identity_leaves_common_word_users_alone():
    """With a user name that is a common word, only the host prefixes change, not /app or file text."""
    prefixes = host_path_prefixes("812 790 0:52 /fast/PROJ/app/harbor_scratch/x /app rw", ["app"])
    text = "cat /app/data.txt\nuser app data\n812 790 0:52 /fast/PROJ/app/harbor_scratch/x /app rw"
    assert redact_identity(text, prefixes, None) == text.replace("/PROJ/app/", "/PROJ/user/")


def test_redact_identity_full_hostname_and_short_name():
    text = "TARGET SOURCE\n/app node0001.cluster.local:/scratch[/x]\nnode node0001"
    assert redact_identity(text, {}, "node0001.cluster.local") == (
        "TARGET SOURCE\n/app sandbox:/scratch[/x]\nnode sandbox"
    )


def test_redact_identity_leaves_longer_words_and_neutral_names_alone():
    prefixes = {"/fast/PROJ/jdoe": "/fast/PROJ/user"}
    text = "user@sandbox:/app$ ls /fast/PROJ/jdoex /fast/PROJ/jdoe.bak node00012"
    assert redact_identity(text, prefixes, "node0001") == text
    assert redact_identity("localhost:8000", {}, "localhost") == "localhost:8000"
    assert redact_identity("", prefixes, "node0001") == ""


def _redacting_session(
    mountinfo_result: SimpleNamespace, environment_dir: Path = Path("/missing")
) -> _RedactingTmuxSession:
    session = _RedactingTmuxSession.__new__(_RedactingTmuxSession)
    with patch.object(TmuxSession, "__init__", return_value=None):
        _RedactingTmuxSession.__init__(session)
    session._redact_user, session._redact_hostname = "jdoe", "node0001"
    session.environment = SimpleNamespace(
        exec=AsyncMock(return_value=mountinfo_result), environment_dir=environment_dir
    )
    return session


def test_redacting_session_hides_task_store_owner(tmp_path: Path):
    """The owner of the task's directory (a colleague's task store) is hidden as well."""
    mountinfo = (
        _CONTAINER_MOUNTINFO + "815 790 0:52 /large/ue/colleague/tasks/t1/environment/files /staging/env_files ro\n"
    )
    session = _redacting_session(SimpleNamespace(return_code=0, stdout=mountinfo), environment_dir=tmp_path)
    with (
        patch.object(Path, "owner", lambda self: "colleague" if self == tmp_path else "other"),
        patch.object(TmuxSession, "capture_pane", AsyncMock(return_value=mountinfo)),
    ):
        redacted = asyncio.run(session.capture_pane())
    assert "/large/ue/user/tasks/t1/environment/files" in redacted
    assert "colleague" not in redacted and "jdoe" not in redacted


def test_owner_of_missing_path_is_none(tmp_path: Path):
    assert _owner(tmp_path / "missing") is None


def test_redacting_session_hides_this_process_identity():
    """The session reads the container's mount table once and redacts its host paths and the node."""
    session = _redacting_session(SimpleNamespace(return_code=0, stdout=_CONTAINER_MOUNTINFO))
    pane = "/fast/PROJ/jdoe/harbor_scratch on node0001"
    with patch.object(TmuxSession, "capture_pane", AsyncMock(return_value=pane)):
        for _ in range(2):
            redacted = asyncio.run(session.capture_pane(capture_entire=True))
            assert redacted == "/fast/PROJ/user/harbor_scratch on sandbox"
    session.environment.exec.assert_awaited_once_with("cat /proc/self/mountinfo")


def test_redacting_session_retries_unreadable_mount_table():
    """If the mount table cannot be read, the node is still hidden and the next capture tries again."""
    session = _redacting_session(SimpleNamespace(return_code=1, stdout=""))
    with patch.object(TmuxSession, "capture_pane", AsyncMock(return_value="on node0001")):
        for _ in range(2):
            assert asyncio.run(session.capture_pane()) == "on sandbox"
    assert session.environment.exec.await_count == 2


def test_setup_uses_redacting_session_and_matches_parent():
    """setup() starts a _RedactingTmuxSession with the parent's arguments; the parent is the pinned copy."""
    agent = SimpleNamespace(
        _record_terminal_session=False,
        name=lambda: "terminus-2-nemo-gym",
        _tmux_pane_width=160,
        _tmux_pane_height=40,
    )
    environment = SimpleNamespace(trial_paths=SimpleNamespace(agent_dir=Path("/x")))
    with (
        patch.object(TmuxSession, "__init__", return_value=None) as init,
        patch.object(TmuxSession, "start", AsyncMock()) as start,
    ):
        asyncio.run(Terminus2NemoGym.setup(agent, environment))
    assert isinstance(agent._session, _RedactingTmuxSession)
    assert (
        init.call_args.kwargs["pane_width"] == 160 and init.call_args.kwargs["session_name"] == "terminus-2-nemo-gym"
    )
    start.assert_awaited_once()
    # Our setup() copies Terminus2.setup but for the session class: fail when a harbor bump changes it.
    assert _body(Terminus2NemoGym.setup).replace("_RedactingTmuxSession(", "TmuxSession(") == _body(Terminus2.setup)


def _body(function) -> str:
    """The function's statements without its docstring, normalized by ast.unparse."""
    body = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0].body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


def _query_llm_calls(error: Exception, enable_summarize: bool) -> int:
    """How many times Terminus2NemoGym._query_llm sends the prompt when every call raises error."""
    chat = SimpleNamespace(chat=AsyncMock(side_effect=error))
    agent = SimpleNamespace(_enable_summarize=enable_summarize, logger=MagicMock(), _api_request_times=[])
    with pytest.raises(type(error)):
        asyncio.run(Terminus2NemoGym._query_llm(agent, chat, "prompt", (None, None, None)))
    return chat.chat.await_count


def test_query_llm_does_not_retry_a_full_context_without_summarization():
    """With summarization off, a full context ends the episode after one call, not three."""
    assert _query_llm_calls(ContextLengthExceededError("full"), enable_summarize=False) == 1


def test_query_llm_still_retries_other_errors_and_summarization():
    """Other errors are retried as in Terminus2, and so is a full context with summarization on
    (here its handler fails without a session, so the error it raises is retried)."""
    assert _query_llm_calls(RuntimeError("down"), enable_summarize=False) == 3
    chat = SimpleNamespace(chat=AsyncMock(side_effect=ContextLengthExceededError("full")))
    agent = SimpleNamespace(_enable_summarize=True, logger=MagicMock(), _api_request_times=[])
    with pytest.raises(RuntimeError, match="without session"):
        asyncio.run(Terminus2NemoGym._query_llm(agent, chat, "prompt", (None, None, None)))
    assert chat.chat.await_count == 3
