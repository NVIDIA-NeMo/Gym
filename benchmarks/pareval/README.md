# ParEval (CPU)

[ParEval](https://github.com/parallelcodefoundry/ParEval) (Nichols et al., "Can Large Language Models Write
Parallel Code?", HPDC 2024) asks a model to write the body of a C++ function in a given parallel programming model,
then builds the answer with ParEval's own drivers and checks the result against a serial baseline. This benchmark
runs ParEval's CPU prompts: serial C++, OpenMP, MPI, MPI+OpenMP and Kokkos, 60 problems each, 300 tasks. The CUDA and
HIP prompts are left out.

- **Reward**: `1.0` when the answer builds and every run configuration exits 0 and prints `Validation: PASS`, else
  `0.0`.
- **Metrics**: `pass@1[avg-of-k]/accuracy` overall and per parallelism model (`omp/pass@1[avg-of-1]/accuracy` and so
  on), as ParEval reports pass@1 per execution model. Speedup and efficiency are not measured.
- **Harness**: `simple_agent`, one reply with no tools (`max_steps: 1`), behind the `legacy_agent` environment server.
- **Grader**: `resources_servers/pareval`. Every answer is built and run in a fresh OpenSandbox sandbox with no
  network. No other sandbox provider is accepted, so model-written code never runs on the Gym host.
- **Fail-closed startup**: the server refuses to start, so nothing is graded, unless `sandbox_provider` resolves to
  exactly one OpenSandbox block that connects over `https://` with `connection.tls_verify: true`, and that
  deployment's provider declares it can apply the `no_network` rule (`networking.enforces_network_policy: true`).
  The provider writes the sandbox network policy from that rule, and a `network_policy` in
  `sandbox_config.provider_options` is refused. Naming OpenSandbox is not taken as proof of enforcement: the
  operator's declaration is required, and the shipped provider defaults (`http`, `tls_verify: false`, no
  declaration) are refused.

## Provenance

| | |
| --- | --- |
| Source | https://github.com/parallelcodefoundry/ParEval |
| Revision | `9e2a9afafa2c9686fdd3310defde0f9a8c3731c1` (develop, 2025-11-04) |
| License | MIT, Copyright (c) 2023-2024 Parallel Software and Systems Group, University of Maryland |
| Prompts | `prompts/generation-prompts.json` (SHA-256 `3b6f350d...`), the 300 entries whose `parallelism_model` is `serial`, `omp`, `mpi`, `mpi+omp` or `kokkos`, in file order |
| Problem sizes | `drivers/problem-sizes.json` (SHA-256 `8bbdccc7...`) |
| Grading drivers | `drivers/cpp`, built into the sandbox image from the same revision |

The repository keeps only ParEval's chat template, five example prompts and the conventions the grader follows, with
ParEval's license, as `third-party-notices.md` lists. `prepare.py` downloads the two JSON files at the pinned revision
and checks their digests. `resources_servers/pareval/sandbox/Dockerfile` fetches `drivers/cpp` and ParEval's
`LICENSE` into the image at the same revision, and builds Kokkos 4.7.01 (Apache-2.0 WITH LLVM-exception).

Task IDs are `pareval-<parallelism_model>-<problem name>`, for example `pareval-mpi+omp-13_geometry_closest_pair_2d`.

## Task contract

Each row carries ParEval's chat template from `generate/generate-openai.py`, unchanged: the system message and a user
message with the function's signature and doc comment in a `cpp` block. The model sees nothing else. The grader takes
the last fenced code block of the reply (or the whole reply when it has none), after dropping reasoning blocks, then
drops a repeated prompt or signature and closes any braces the reply left open. It writes the prompt, with ParEval's
`NO_INLINE` patch on the signature, plus that body as `generated-code.hpp` and builds it with ParEval's model driver
and the problem's benchmark driver. The benchmark driver computes the expected result with ParEval's serial baseline
at run time. No expected output is in the row or the request.

Builds use ParEval's compilers and flags (`g++` or `mpicxx`, `-std=c++17 -O3`, `-fopenmp` for OpenMP models).
These parts differ from a stock ParEval run:

| | ParEval | This benchmark |
| --- | --- | --- |
| Run configurations | `srun`, up to 64 threads and 512 ranks | one 8-CPU sandbox. OpenMP 1, 4 and 8 threads. MPI 1, 2 and 4 ranks (`mpirun --oversubscribe`). MPI+OpenMP 1x8 and 2x4 (ranks x threads). Kokkos 1 and 8 threads. Serial once |
| Kokkos | Threads backend from the `tpl/kokkos` submodule, built with CMake | Kokkos 4.7.01 OpenMP backend installed in the image, linked directly with `-std=c++20` |
| Timing iterations | 5 | 1 for the serial and MPI drivers, which take the count as an argument. Validation runs before timing, so it is unaffected |
| Timeouts | build 30 s, run 120 s | build 300 s, each run 300 s |
| Answer extraction | strips leading and trailing fences and a repeated prompt | as described above |

Runs stop at the first configuration that fails, as with ParEval's `--early-exit-runs`. A run passes when it exits 0
and the last line of its standard output that starts with `Validation:` says `PASS`, ParEval's rule.

## Scoring, failures and time limits

Grading uses the shared verifier record (`observe_verifier`, path B in the `add-benchmark` skill), which binds each
reward to its response. A wrong answer (no text, a failed build, a failed or timed-out run) is an unmasked `0.0`,
and the response's `outcome` says which. When the sandbox cannot start, a command cannot run, or the runner fails,
the grade is retried on a fresh sandbox up to `inconclusive_verification_retries` times (default 2). If every attempt
fails, the sample is masked with `failure_kind` `provider_unavailable` or `verifier_error`, `evaluation_completed`
is `false`, and the row leaves the score.

There is no episode deadline beyond the model call. The runner enforces `build_timeout_s` and `run_timeout_s` per
build and per run (a timeout scores 0). The whole verification is bounded by
`build_timeout_s + run_timeout_s * <configurations> + exec_grace_s` (`run_verification_sandbox`'s exec timeout), and
exceeding it masks the sample.

## Run it

1. Build the grading image and push it to a registry your OpenSandbox deployment pulls from:

   ```bash
   docker build --platform linux/amd64 -t <registry>/pareval-sandbox:<tag> resources_servers/pareval/sandbox
   docker push <registry>/pareval-sandbox:<tag>
   ```

2. Prepare the 300 rows:

   ```bash
   gym eval prepare --benchmark pareval
   ```

3. Run a smoke with the image by digest, the OpenSandbox endpoint as `https://<host>` in `OPENSANDBOX_DOMAIN` and
   its key in `OPENSANDBOX_API_KEY` (see `nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml`).
   Turn on certificate verification, and declare enforcement only for a deployment whose egress layer enforces
   network policies:

   ```bash
   gym eval run --benchmark pareval --model-type vllm_model \
       --split benchmark --limit 5 --num-repeats 1 \
       --output results/pareval_smoke.jsonl \
       +pareval_sandbox_image=<registry>/pareval-sandbox@sha256:<digest> \
       ++sandbox.opensandbox.connection.tls_verify=true \
       ++sandbox.opensandbox.networking.enforces_network_policy=true
   ```

Sampling settings, token budgets and repeats are set per run, not by the benchmark.

## Limitations

- The verdict is ParEval's reference-compatible one, not independent of the submission. The submitted function is
  compiled into the same executable as ParEval's driver and they share its standard output, from which the runner
  reads the `Validation:` line. A verdict independent of candidate output would need a different protocol, such as
  drivers that report through a channel the submission cannot write. That would change ParEval's drivers and is out
  of scope here, so the benchmark keeps ParEval's semantics.
- The submission runs inside the sandbox with the runner's privileges. The sandbox has no network and is discarded
  after one grade, but a submission that kills the runner or exhausts the sandbox gets a masked row rather than a
  `0.0`. Read masked counts in the run's health report.
- The run configurations are smaller than ParEval's, so a result here is not a ParEval leaderboard number.
- Only correctness (pass@k) is reported.
