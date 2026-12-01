# ShellBench

The 20 public [ShellBench](https://arxiv.org/abs/2611.32946) tasks run as Harbor task folders through
the generic `harbor` environment server. The `shellbench/codex` and `shellbench/claude_code` benchmark
presets run this entry; see [their README](../../../benchmarks/shellbench/README.md).

`python -m benchmarks.shellbench.prepare` clones
[ShellBench/public-tasks](https://github.com/ShellBench/public-tasks) at the pinned revision and
writes the 20 task folders here (gitignored beside this README). `gym dataset validate shellbench
--sandbox opensandbox` and `gym eval run shellbench ...` then resolve the entry name to this folder.
