// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// plain_system_prompt: Pi's default system prompt without the part that points at Pi's own documentation, whose
// paths name the runtime's folder, and without the machine's date, for tasks whose prompt sets their own time.
// Pi 1.5.2 renders the documentation as a <docs> section and adds no date; Pi 0.80 has a block of lines and a date
// line.
// A prompt with neither (a replaced prompt, or one an earlier handler already cleaned) is left to Pi as it is, since
// a returned prompt replaces Pi's structured one for the run.
const DOCUMENTATION = [
  /\n*<docs>\nPi documentation \([^\n]*\):\n[\s\S]*?\n<\/docs>/,
  /\n\nPi documentation \([^\n]*\):(?:\n- [^\n]*)*/,
];
const DATE = /\nCurrent date: \d{4}-\d{2}-\d{2}(?=\n|$)/;

export default function plainPrompt(pi) {
  pi.on("before_agent_start", (event) => {
    const plain = DOCUMENTATION.reduce((prompt, block) => prompt.replace(block, ""), event.systemPrompt).replace(
      DATE,
      "",
    );
    return plain === event.systemPrompt ? undefined : { systemPrompt: plain };
  });
}
