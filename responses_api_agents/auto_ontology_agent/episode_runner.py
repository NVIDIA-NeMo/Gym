# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run one episode of Auto Ontology's ReAct agent, inside the episode's sandbox.

    python episode_runner.py TASK_JSON RESULT_JSON

The Auto Ontology Agent Server delivers this file to the sandbox and runs it with the catalog image's Python, the one
that has Auto Ontology (https://github.com/NVIDIA/auto-ontology). It imports nothing from NeMo Gym.

TASK_JSON holds the task (``question``, ``evidence``, ``database``), the policy's Model Server URL and model name, the
image's settings file (``env_file``) and other settings (``environment``). The episode is the one Auto Ontology's own
``ReactSQLAgent`` runs for a SQL answer: ``run_episode`` with Auto Ontology's reasoning client, which the settings
point at the Model Server, so every model call goes through Gym on the rollout's route. RESULT_JSON gets the submitted
query, or none, Auto Ontology's record of the episode, and the model call that ended it when the loop gave up on one
(``model_failure``).

An Environment Server can take part, for a benchmark such as BIRD-Interact whose user the agent asks. Its
``ask_user`` in ``tools``, called over HTTP at its ``url``, becomes Auto Ontology's own ``ask_user`` tool; ``submit`` is
where the query Auto Ontology accepts goes, as ``{"sql": ...}``. ``custom_prompts`` extends the system prompt.
RESULT_JSON then also gets each question and the reply to the submission. A question the server fails or refuses
replies with the error, which the model reads as the tool's result.

An episode that raises writes RESULT_JSON with ``error`` and exits 1, so the agent reports the cause.
"""

import http.client
import json
import os
import sys
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from string import Template
from typing import Any, Callable


# Auto Ontology's client needs a key; the Model Server holds the provider's.
MODEL_SERVER_API_KEY = "gym-model-server"
# A call of an Environment Server's tool, such as a question its simulated user answers.
TOOL_TIMEOUT_SECONDS = 600


def episode_environment(task: dict[str, Any]) -> dict[str, str]:
    """The settings Auto Ontology reads at import: the image's, then the task's, then its model, which always wins.

    A value may name another setting as ``${NAME}``, such as a source database on the catalog's ``${POSTGRES_PORT}``,
    which each episode sets.
    """
    settings: dict[str, str] = {}
    env_file = task.get("env_file")
    if env_file and Path(env_file).is_file():
        for line in Path(env_file).read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                settings[key.strip()] = value.strip()
    settings.update({str(key): str(value) for key, value in (task.get("environment") or {}).items()})
    settings = {key: Template(value).safe_substitute(settings) for key, value in settings.items()}
    settings.update(
        {
            "REASONING_ENDPOINT": task["model_base_url"],
            "REASONING_MODEL": task["model"],
            "REASONING_API_KEY": MODEL_SERVER_API_KEY,
        }
    )
    return settings


def model_failure(error: BaseException) -> dict[str, Any]:
    """What Gym's outcome policy reads of a model call that the episode gave up on: the HTTP status that the Model
    Server answered, or that the call got no reply."""
    import openai

    status = getattr(error, "status_code", None)
    return {
        "status_code": status if isinstance(status, int) else None,
        "no_reply": isinstance(error, openai.APIConnectionError),
        "error": f"{type(error).__name__}: {error}"[:2000],
    }


class ToolCallError(RuntimeError):
    """A call of an Environment Server's tool that the server did not answer.

    ``refused`` is True when the server refused the call's arguments (HTTP 422), which the model can correct.
    Otherwise the call got no usable reply: a refused connection, a timeout, a server error, or a refusal the model
    cannot correct (a missing or ungranted token, an unknown tool, an episode the server does not hold). The task
    cannot go on without the server, so the activation fails as an infrastructure error, not as the model's.
    """

    def __init__(self, message: str, *, refused: bool) -> None:
        super().__init__(message)
        self.refused = refused


def call_tool(endpoint: dict[str, Any], arguments: dict[str, Any]) -> str:
    """POST ``arguments`` to an Environment Server's tool and return its reply: a JSON string's text, or the JSON.

    A call the server does not answer raises ToolCallError.
    """
    headers = {"Content-Type": "application/json", **endpoint.get("headers", {})}
    if cookies := endpoint.get("cookies"):
        headers["Cookie"] = "; ".join(f"{name}={value}" for name, value in cookies.items())
    request = urllib.request.Request(
        endpoint["url"], data=json.dumps(arguments).encode(), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=TOOL_TIMEOUT_SECONDS) as response:
            reply = response.read().decode(errors="replace")
    except urllib.error.HTTPError as error:
        # The body only explains the failure: one that does not arrive whole leaves the failure as it is.
        try:
            body = error.read().decode(errors="replace")
        except (OSError, http.client.HTTPException) as read_error:
            body = f"(no body: {type(read_error).__name__}: {read_error})"
        raise ToolCallError(f"The tool call failed with HTTP {error.code}: {body[:2000]}", refused=error.code == 422)
    except (OSError, http.client.HTTPException) as error:
        # No reply, or a reply cut short (IncompleteRead, a reset connection): the server may have counted the call.
        raise ToolCallError(f"The tool call failed: {type(error).__name__}: {error}", refused=False) from error
    try:
        output = json.loads(reply)
    except json.JSONDecodeError:
        return reply
    return output if isinstance(output, str) else reply


def ask_user(task: dict[str, Any], calls: list[dict[str, Any]]) -> Callable[[str], str] | None:
    """The task's ``ask_user`` tool, as Auto Ontology's ``ToolContext.ask_user``: it takes the model's question and
    returns the user's reply, and records each call in ``calls``. None when the task has no user to ask.

    A call the server refused replies with the refusal, which the model reads. A call that got no reply is recorded
    with its error: Auto Ontology's loop catches what ``ask_user`` raises, so ``run`` raises it once the loop returns.
    """
    tool = next(
        (tool for tool in task.get("tools") or [] if tool["definition"]["function"]["name"] == "ask_user"), None
    )
    if tool is None:
        return None

    def ask(question: str) -> str:
        arguments = {"question": question}
        try:
            reply = call_tool(tool, arguments)
        except ToolCallError as error:
            calls.append({"name": "ask_user", "arguments": arguments, "error": str(error), "refused": error.refused})
            if error.refused:
                return str(error)
            raise
        calls.append({"name": "ask_user", "arguments": arguments, "reply": reply})
        return reply

    return ask


def run(task: dict[str, Any]) -> dict[str, Any]:
    """Answer the task's question with one ReAct episode, as Auto Ontology's ReactSQLAgent does."""
    os.environ.update(episode_environment(task))

    from auto_ontology.connectors import get_connectors
    from auto_ontology.retrieval.text_to_sql.react import loop
    from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
    from auto_ontology.retrieval.text_to_sql.react.loop import run_episode
    from auto_ontology.retrieval.text_to_sql.react.run_sql import connector_for
    from auto_ontology.utils.llm_invoke import get_llm_client

    database = task["database"]
    # The connectors the catalog was ingested with (CONNECTION_STRINGS), so their names match the catalog's.
    connectors = {connector.database_name: connector for connector in get_connectors()}
    if database not in connectors:
        raise KeyError(f"No source database {database!r}; the catalog has {sorted(connectors)}")
    calls: list[dict[str, Any]] = []
    asker = ask_user(task, calls)
    if asker is not None:
        # Auto Ontology offers its ask_user tool only with this setting on, and only to a caller that sets ask_user.
        os.environ["TEXT_TO_SQL_REACT_ASK_USER"] = "true"
    # The ReAct tools open the catalog's retrievers themselves.
    context = ToolContext(
        connectors=[connectors[database]],
        database_name=database,
        information_answers=False,
        question=task["question"],
        ask_user=asker,
    )
    # The loop ends with "model_error" and keeps only the text of the model call it gave up on: keep the error itself.
    failures: list[BaseException] = []
    invoke = loop.invoke_with_retry

    def invoke_with_retry(*args: Any, **kwargs: Any) -> Any:
        try:
            return invoke(*args, **kwargs)
        except Exception as error:
            failures.append(error)
            raise

    loop.invoke_with_retry = invoke_with_retry
    result = run_episode(
        get_llm_client(),
        context,
        question=task["question"],
        evidence=task.get("evidence") or None,
        dialect=getattr(connector_for(context), "dialect", None),
        custom_prompts=task.get("custom_prompts") or None,
    )
    if undelivered := [call for call in calls if "error" in call and not call["refused"]]:
        raise ToolCallError(undelivered[0]["error"], refused=False)
    submission = result.submission
    sql = submission.sql if submission is not None and submission.db_response is not None else None
    submit = task.get("submit")
    return {
        "sql": sql,
        "reason": result.reason,
        "tool_calls": result.tool_calls,
        "trajectory": result.trajectory,
        "model_failure": model_failure(failures[-1]) if result.reason == "model_error" else None,
        "environment_tool_calls": calls,
        "submit_reply": call_tool(submit, {"sql": sql}) if submit and sql else None,
    }


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    task_path, result_path = (Path(arg) for arg in argv)
    try:
        result = run(json.loads(task_path.read_text()))
    except Exception as error:
        traceback.print_exc()
        result_path.write_text(json.dumps({"error": f"{type(error).__name__}: {error}"[:4000]}))
        return 1
    result_path.write_text(json.dumps(result, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
