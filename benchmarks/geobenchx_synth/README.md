# GeoBenchX synth (held-out)

The 555 held-out synthetic GeoBenchX-style tasks over Georgia and Colorado, generated from templates by
`resources_servers/geobenchx_synth/prepare/generate.py`. The task rows are built locally from openly licensed
data and are not committed; see `resources_servers/geobenchx_synth/README.md` and `DATA-ATTESTATION.md`.

## Prepare and run

Build the tasks first, then point the prepare step at the directory that holds `heldout.jsonl`:

```bash
gym eval prepare --benchmark geobenchx_synth \
  --override "++prepare_script_args.tasks_dir=/path/to/tasks"
```

The prepare step checks the row count (555), the split and the task IDs, then writes
`benchmarks/geobenchx_synth/data/geobenchx_synth_benchmark.jsonl`.
