# ParEval provenance

These files retain or adapt material from `https://github.com/parallelcodefoundry/ParEval`, revision
`9e2a9afafa2c9686fdd3310defde0f9a8c3731c1`:

- `benchmarks/pareval/prepare.py` keeps the chat template (`SYSTEM_TEMPLATE`, `PROMPT_TEMPLATE`) and the CPU
  function-name pattern of `generate/generate-openai.py` unchanged.
- `resources_servers/pareval/data/example.jsonl` packages five prompts of `prompts/generation-prompts.json` and their
  sizes from `drivers/problem-sizes.json` unchanged.
- `resources_servers/pareval/app.py` (`patch_prompt`) follows `patch_prompt` of `drivers/cpp/cpp_driver_wrapper.py`.
- `resources_servers/pareval/sandbox/sandbox_runner.py` takes its compilers, flags and model macros from
  `drivers/build-configs.json` and `drivers/cpp/cpp_driver_wrapper.py`, and its `Validation:` rule from
  `drivers/driver_wrapper.py`.

The full prompt list, the problem sizes and the C++ drivers are not part of this repository: `prepare.py` downloads
the two JSON files and `resources_servers/pareval/sandbox/Dockerfile` fetches `drivers/cpp` and `LICENSE` into the
grading image, all at the revision above.

ParEval's license follows:

Copyright (c) 2023-2024, Parallel Software and Systems Group, University of
Maryland.

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
