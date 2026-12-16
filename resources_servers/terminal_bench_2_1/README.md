# Description

> [!WARNING]
> **Legacy.** Terminal-Bench 2.1 now runs on the [`harbor` environment server](../../environment_servers/harbor/README.md)
> from the task folders of [`environments/harbor/terminal_bench_2_1`](../../environments/harbor/terminal_bench_2_1/README.md):
> `gym eval run --benchmark terminal_bench_2_1`, `terminal_bench_2_1/opencode` or `terminal_bench_2_1/openclaw`. This server still backs
> `terminal_bench_2_1/nooa`, `terminal_bench_2_1/inkling_small` and the `*_legacy_agent` recipes, and will be retired
> once they move. Do not build new benchmarks or harness pairings on it; see
> [the benchmark README](../../benchmarks/terminal_bench_2_1/README.md#differences-from-the-resources-server-path)
> for how its scores differ from the Harbor path's.

Data links: ?

# Quickstart
## Apply golden patches
### Start resources server
```bash
gym env start \
    --config resources_servers/terminal_bench_2_1/configs/terminal_bench_2_1.yaml \
    --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml \
    +terminal_bench_2_1_resources_server.resources_servers.terminal_bench_2_1.debug=true \
    +terminal_bench_2_1_resources_server.resources_servers.terminal_bench_2_1.is_verifying_golden_patch=true
```

### Full Terminal Bench 2.1 golden patch smoke test
In a separate terminal:
```bash
gym eval prepare --config benchmarks/terminal_bench_2_1/terminus_2_legacy_agent.yaml

python resources_servers/terminal_bench_2_1/apply_golden_patch.py \
    +benchmark_jsonl=benchmarks/terminal_bench_2_1/data/benchmark.jsonl \
    +limit=...  # No limit for full samples
```

Expected golden patch resolve rates:
```bash

```

# Prefix pass@K

`benchmarks/prefix_pass_k/terminal_bench_2_1.yaml` runs this server for prefix pass@K, where a row is one step of a
captured trajectory rather than the whole task. It turns on five settings, all off by default:

- `per_test_reward`: the reward is whether every test the row names in `target_tests` and `no_break_tests` passes in
  the run's CTRF report (`/logs/verifier/ctrf.json`); `/tests` and `/logs/verifier` are emptied first. The response
  carries each test's status (`tests`) and the task-level `reward.txt` value (`task_reward`). A run that writes no
  report is a masked verifier failure.
- `missing_report_is_failure`: with `per_test_reward`, a run that writes no report scores 0 instead
  (`terminal_bench_2_1:tests_timed_out` or `terminal_bench_2_1:no_test_report`), unless the sandbox failed or the test
  output shows the environment stopped it (the test script's downloads failing, dpkg held).
- `prepare_package_sources: false`: no package-source snapshot and no `apt-get update` before the agent; the captured
  trajectories started from the bare image.
- `apply_test_sh_patches: false`: the tests run as the reference ran them.
- Rows may carry `sandbox_resources` (the task's `task.toml` limits; the config's scheduling requests are clamped to
  them) and `verifier_timeout_s`.

See `benchmarks/prefix_pass_k/terminal-bench.md`.

# Licensing information
Code: ?
Data: ?

Dependencies
- nemo_gym: Apache 2.0
?
