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
"""plain-prompt.mjs on the prompts Pi builds, shortened: Pi 1.5.2's structured sections, with the documentation in
<docs> and no date, and Pi 0.80.2's block of lines, which ends with the machine's date and the working directory. The
task's own instructions carry a date line of their own, which must stay."""

import shutil
import subprocess
from pathlib import Path

import pytest


pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node is required to execute Pi extensions")

_PRELUDE = """
import assert from 'node:assert/strict';
const { default: install } = await import(process.argv[1]);
const handlers = {};
install({ on: (name, handler) => { handlers[name] = handler; } });
const plain = (systemPrompt, cwd = '/workspace') =>
  handlers.before_agent_start({ systemPrompt, systemPromptOptions: { cwd } })?.systemPrompt;
const task = 'You act for the task.\\nCurrent date: 2020-01-01\\n- a line of the task';
"""


def _run(script: str) -> None:
    extension = Path(__file__).parents[1] / "plain-prompt.mjs"
    result = subprocess.run(
        [shutil.which("node"), "--input-type=module", "-e", _PRELUDE + script, extension.as_uri()],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=15,
    )
    assert result.returncode == 0, result.stderr + result.stdout


def test_pi_1_5_2s_documentation_goes_and_the_tasks_date_stays() -> None:
    _run(
        """
const sections = (...parts) => parts.join('\\n\\n');
const preamble = 'You are a coding assistant running inside pi, a coding agent harness.';
const rules = '<rules>\\n- Be concise in your responses\\n</rules>';
const docs = [
  '<docs>',
  'Pi documentation (read only when the user asks about the harness itself, its SDK, extensions, themes, skills, ' +
    'or TUI):',
  '- Main documentation: /tmp/runtime-1.5.2/pi/README.md',
  '- Additional docs: /tmp/runtime-1.5.2/pi/docs',
  '- Examples: /tmp/runtime-1.5.2/pi/examples (extensions, custom tools, SDK)',
  '</docs>',
].join('\\n');
const addendum = `<addendum>\\n${task}\\n</addendum>`;
const cwd = '<cwd>\\n/workspace\\n</cwd>';
// append mode: the documentation goes, the appended task stays whole
assert.equal(plain(sections(preamble, rules, docs, addendum, cwd)), sections(preamble, rules, addendum, cwd));
// replace mode has neither part: Pi keeps its own, structured prompt, the task's date line in it
assert.equal(plain(sections(task, cwd)), undefined);
"""
    )


def test_pi_0_80s_documentation_and_date_go_and_the_tasks_date_stays() -> None:
    _run(
        """
const docs = [
  'Pi documentation (read only when the user asks about pi itself, its SDK, extensions, themes, skills, or TUI):',
  '- Main documentation: /tmp/runtime-0.80.2/pi/README.md',
  '- Additional docs: /tmp/runtime-0.80.2/pi/docs',
  '- Examples: /tmp/runtime-0.80.2/pi/examples (extensions, custom tools, SDK)',
  '- Always read pi .md files completely and follow links to related docs (e.g., tui.md for TUI API details)',
].join('\\n');
const head = 'You are an expert coding assistant.\\n\\nGuidelines:\\n- Be concise in your responses';
const footer = '\\nCurrent date: 2026-10-31\\nCurrent working directory: /workspace';
// append mode: the documentation block and Pi's date go; the task's date line, earlier, stays
assert.equal(plain(`${head}\\n\\n${docs}\\n\\n${task}${footer}`),
             `${head}\\n\\n${task}\\nCurrent working directory: /workspace`);
// replace mode: no documentation, and Pi still ends the prompt with its date and the working directory
assert.equal(plain(task + footer), `${task}\\nCurrent working directory: /workspace`);
// Pi writes a Windows working directory with forward slashes
assert.equal(plain(`${task}\\nCurrent date: 2026-10-31\\nCurrent working directory: C:/work`, 'C:\\\\work'),
             `${task}\\nCurrent working directory: C:/work`);
"""
    )


def test_a_date_line_is_pis_only_where_pi_puts_it() -> None:
    _run(
        """
// the date and working directory lines of the task's own text, not at the end of the prompt Pi built
const taskFooter = '\\nCurrent date: 2020-01-01\\nCurrent working directory: /workspace';
assert.equal(plain(`Custom.${taskFooter}\\n\\nMore of the task.\\n\\n<cwd>\\n/workspace\\n</cwd>`), undefined);
// a working directory other than the session's
assert.equal(plain(`Custom.${taskFooter}`, '/home/task'), undefined);
// a session whose working directory Pi does not report
assert.equal(handlers.before_agent_start({ systemPrompt: `Custom.${taskFooter}` }), undefined);
"""
    )
