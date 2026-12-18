# ShellBench

The 20 public [ShellBench](https://arxiv.org/abs/2611.32946) tasks run as Harbor task folders through
the generic `harbor` environment server. The `shellbench/codex` and `shellbench/claude_code` benchmark
presets run this entry; see [their README](../../../benchmarks/shellbench/README.md).

`python -m benchmarks.shellbench.prepare` downloads the pinned public release from the Hugging Face Hub
([`OpenClaw/ShellBench`](https://huggingface.co/datasets/OpenClaw/ShellBench)) and writes its 20 task folders
into this directory (gitignored beside this README).
`gym dataset validate shellbench --sandbox opensandbox` and `gym eval run shellbench ...` then
resolve the entry name to this folder.
