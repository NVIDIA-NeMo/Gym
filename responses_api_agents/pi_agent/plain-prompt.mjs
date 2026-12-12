// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// plain_system_prompt: Pi's default system prompt without the part that points at Pi's own documentation, whose
// paths name the runtime's folder, and without the machine's date, for tasks whose prompt sets their own time.
// Pi 1.5.2 renders the documentation as a <docs> section and adds no date; Pi 0.80 has a block of lines, and ends
// the prompt it builds with a date line and then the working directory.
// Only those parts of Pi's own go: the task's instructions, a date line of theirs included, stay as they are. A
// prompt with neither part (a replaced prompt on Pi 1.5.2, or one an earlier handler already cleaned) is left to Pi
// as it is, since a returned prompt replaces Pi's structured one for the run.
const DOCUMENTATION = [
  /\n*<docs>\nPi documentation \([^\n]*\):\n[\s\S]*?\n<\/docs>/,
  /\n\nPi documentation \([^\n]*\):(?:\n- [^\n]*)*/,
];
const DATE = /\nCurrent date: \d{4}-\d{2}-\d{2}$/;

// Pi 0.80's date line is the one right before the working directory line that ends the prompt as Pi built it. The
// adapter loads this extension before any other that edits the prompt, so the prompt it gets ends there.
function withoutPisDate(prompt, cwd) {
  if (typeof cwd !== "string") return prompt;
  const footer = `\nCurrent working directory: ${cwd.replace(/\\/g, "/")}`;
  if (!prompt.endsWith(footer)) return prompt;
  return prompt.slice(0, -footer.length).replace(DATE, "") + footer;
}

export default function plainPrompt(pi) {
  pi.on("before_agent_start", (event) => {
    const withoutDocs = DOCUMENTATION.reduce((prompt, block) => prompt.replace(block, ""), event.systemPrompt);
    const plain = withoutPisDate(withoutDocs, event.systemPromptOptions?.cwd);
    return plain === event.systemPrompt ? undefined : { systemPrompt: plain };
  });
}
