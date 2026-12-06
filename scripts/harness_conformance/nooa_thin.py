# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scripted model replies in the form Atom works in: Python cells and a ``Done`` result."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from .probes import ANSWER, Probe


@dataclass
class AtomProbe(Probe):
    """Atom runs shell commands in its own ``Shell()`` and ends a task with ``return_result(Done(...))``."""

    native_tool_calls: list[dict] = field(default_factory=list, init=False)

    def _tool(self, body: dict) -> tuple[str, dict, dict]:
        name, arguments, namespaces = super()._tool(body)
        if "code" in arguments:
            arguments["code"] = arguments["code"].replace("await self.shell.run(", "await Shell().run(")
        return name, arguments, namespaces

    def _finish(self, body: dict) -> tuple[str, dict, dict] | None:
        finish = super()._finish(body)
        if finish is None or "code" not in finish[1]:
            return finish
        name, _, namespaces = finish
        code = (
            f"return_result(Done(explanation={ANSWER!r}, result=TaskResult(solution_description={ANSWER!r}, "
            f"evidence={ANSWER!r}, how_to_verify={ANSWER!r}, report={ANSWER!r})))"
        )
        return name, {"code": code}, namespaces

    def _observe_tool_results(self, body: dict) -> None:
        super()._observe_tool_results(body)
        # A cell is acknowledged first; its output reaches the model in a later user-side PythonOutput item.
        history = [item for item in body.get("input", []) if isinstance(item, dict)]
        texts = [_text(item.get("content")) for item in history if _is_user(item)]
        # Cells Atom runs on its own (its prefilled first cell) are tool executions too. The requests
        # are the independent witness of them: the call item, and the output the model was shown.
        scripted = {call["id"] for call in self.tool_calls}
        if self.finish_call:
            scripted.add(self.finish_call["id"])
        # A summary can collapse a cell out of later requests: keep every cell ever seen.
        known = {call["id"] for call in self.native_tool_calls}
        for item in history:
            if item.get("type") != "function_call" or item.get("call_id") in scripted | known:
                continue
            try:
                arguments = json.loads(item.get("arguments") or "{}")
            except ValueError:
                arguments = {}
            self.native_tool_calls.append(
                {"id": item["call_id"], "name": item.get("name"), "arguments": arguments, "outputs": []}
            )
        for call in self.tool_calls + self.native_tool_calls:
            outputs = [text for text in texts if f"PythonOutput(tool_call_id={call['id']!r}," in text]
            if not outputs:
                continue
            call["outputs"] = outputs
            if "token" in call:
                call["result_seen"] = any(call["token"] in output for output in outputs)
            else:
                call["executed"] = True
                call["exit_code"] = int(not any("ResultStatus.COMPLETE" in output for output in outputs))

    def save(self) -> None:
        super().save()
        path = self.directory / "witness.json"
        witness = json.loads(path.read_text())
        witness["native_tool_calls"] = self.native_tool_calls
        path.write_text(json.dumps(witness, indent=2) + "\n")


def _is_user(item: object) -> bool:
    return isinstance(item, dict) and item.get("role") == "user"


def _text(content: object) -> str:
    """A message's text, whether it is a string or a list of text parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return ""


@dataclass
class AtomToolProbe(AtomProbe):
    """Atom reaches the task only through the environment's ``bash`` tool, called from its cells as ``self.task_tools``."""

    def _tool(self, body: dict) -> tuple[str, dict, dict]:
        name, arguments, namespaces = Probe._tool(self, body)
        command = self.tool_calls[-1]["arguments"]["code"].split("await self.shell.run(", 1)[1].split(")\n", 1)[0]
        arguments["code"] = (
            f"reply = await self.task_tools.bash(command={command})\n"
            "print(reply['stdout'], end='')\n"
            "if reply['exit_code']:\n"
            "    raise RuntimeError(f\"shell exited with code {reply['exit_code']}\")"
        )
        return name, arguments, namespaces
