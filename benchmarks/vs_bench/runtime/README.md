# VS-Bench evaluator runtime

The evaluator runs separately from Gym and the model server. The candidate
builder targets Linux ARM64 and Python 3.10, matching the HSG runs. It is based
on the hash-locked dependency inputs and build procedure used by those runs.
The extracted builder completed on an HSG ARM64 Gym runtime image, followed by
scorer and real-model smoke checks. Other platforms need their own lock and
validation.

The provisioning tools and [VS-Bench adapter](../README.md) are included in the
same Gym checkout. Use the source-preparation commands below before evaluation.
This full evaluator runtime is separate from the small Kuhn Poker parser runtime
that the resources server's tests prepare for CI fixtures.

Inside a disposable build allocation with network access, install `uv`, a
C++17 compiler, `git`, `pkg-config`, SDL2 and zlib development headers. Choose
an absolute, persistent Python 3.10 executable and an unused absolute venv path:

```bash
bash benchmarks/vs_bench/runtime/build_linux_arm64.sh /absolute/new-venv /absolute/python3.10
```

The builder refuses an existing target and leaves failed builds for inspection.
It installs the locked Python dependencies, rebuilds OpenSpiel 1.4 with Hanabi
if necessary, verifies the SHA-256 of the ALE source archive from a pinned
upstream commit, builds ALE, and checks the Pong ROM against pinned wheel and
ROM hashes. `BUILD_COMPLETE` records only that the
build checks passed: it is not a benchmark or sandbox qualification. The ALE
archive hash was recorded from the pinned upstream download and is checked
separately from the Python dependency lock; a shared artifact still needs the
deployment's provenance review. Record the
container identity, build logs, `installed.txt`, and lock digest with releases.

Package the prepared interpreter, venv and verified author source into the
task image. Preserve absolute interpreter paths and put the source at
`/opt/vs-bench/author`. Package the same source variant and runtime into a
separate verifier image with the verified perception parquet files at
`/opt/vs-bench/dataset`. Set `VS_BENCH_TASK_IMAGE` and
`VS_BENCH_VERIFIER_IMAGE` to the resulting image references. The operator
should pin image digests for repeatable evaluation. Gym's sandbox provider
starts the images without network access and owns their teardown.
Run real gameplay, scorer, and cancellation checks on the target provider
and images before using this runtime for a reported result.

## Reference source and data

Starting with a local checkout of `https://github.com/zelaix/VS-Bench` that
contains commit `2c3531cdf91d1b620b4a9015126a242eb305a4d0`, export that commit
to an empty directory without copying local checkout changes. For example:

```bash
mkdir /absolute/clean-vs-bench-source
git -C /absolute/author-checkout archive 2c3531cdf91d1b620b4a9015126a242eb305a4d0 | \
  tar -x -C /absolute/clean-vs-bench-source
python -m benchmarks.vs_bench.prepare_patched_source \
  /absolute/clean-vs-bench-source /absolute/new-kaz-fixed-source
```

The last command verifies the pinned source-file manifest, creates a separate
destination, and records the patch identity. Use the clean export for upstream
scoring or the separate export for `kaz_numpy_labels_v1`; do not mix them.

With `huggingface_hub` installed in a separate provisioning environment,
retrieve the pinned released dataset and retain the returned snapshot path:

```python
from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="VS-Bench/VS-Bench",
    repo_type="dataset",
    revision="30ef045024e1f4a778166f274767f6c8d354c676",
    allow_patterns=["reasoning/*.parquet", "perception/*.parquet"],
)
print(path)
```

Set `VS_BENCH_DATASET_ROOT` to that snapshot, not its parent cache directory.
The prepare script checks the parquet bytes against the released file hashes
even when the source directory is named after the pinned revision. The released
KAZ perception file has 300 examples; the other nine have 400 each.
