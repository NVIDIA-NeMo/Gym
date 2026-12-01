# Egress allow-lists

Per-task hosts that a benchmark's sandboxes may reach under the deny-all egress default. Each file is vendored
unchanged from the Model Factory forge repository (revision in its header), so update it by copying the new file.
The format and how a list becomes an egress policy are in `nemo_gym/utils/network_policy.py`; the benchmarks that
use a file set `egress_allow_list` (see the sandbox best-practices page).

| File | Benchmark |
|------|-----------|
| `terminal_bench_2_1.yaml` | Terminal-Bench 2.1 (`terminal_bench_2_1`) |
| `terminal_bench_4.yaml` | Terminal-Bench 4 (`terminal_bench_4`) |
| `sweep_lite.yaml`, `agents_last_exam.yaml`, `posttrainbench.yaml`, `programbench.yaml` | Not in Gym yet |

The lists leave out the model server and the package mirror; name the model server in `sandbox_model_server` and
pass the mirror in `egress_extra_hosts`.
