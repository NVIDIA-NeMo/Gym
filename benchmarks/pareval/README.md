# ParEval (CPU)

[ParEval](https://github.com/parallelcodefoundry/ParEval) (Nichols et al., "Can Large Language Models Write
Parallel Code?", HPDC 2024, MIT license) asks a model to write the body of a C++ function in a given parallel
programming model. This benchmark runs its 300 CPU prompts: serial C++, OpenMP, MPI, MPI+OpenMP and Kokkos, 60
problems each. The CUDA and HIP prompts are left out.

The model gets ParEval's own chat template and replies once with no tools (`simple_agent`). `resources_servers/pareval`
builds the answer with ParEval's drivers in a fresh OpenSandbox sandbox with no network and checks it against
ParEval's serial baseline. Reward is `1.0` when it builds and every run configuration prints `Validation: PASS`, else
`0.0`. Metrics are pass@1 overall and per parallelism model. A sample whose grading fails for infrastructure reasons
is masked, not scored `0.0`.

Source: ParEval revision `9e2a9afafa2c9686fdd3310defde0f9a8c3731c1`. `prepare.py` downloads the prompts and problem
sizes at that revision and checks their digests. License notices are in `third-party-notices.md`.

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
   its key in `OPENSANDBOX_API_KEY`. The server refuses to start unless certificate verification is on and the
   deployment declares that it enforces network policies:

   ```bash
   gym eval run --benchmark pareval --model-type vllm_model \
       --split benchmark --limit 5 --num-repeats 1 \
       --output results/pareval_smoke.jsonl \
       +pareval_sandbox_image=<registry>/pareval-sandbox@sha256:<digest> \
       ++sandbox.opensandbox.connection.tls_verify=true \
       ++sandbox.opensandbox.networking.enforces_network_policy=true
   ```

Results use one 8-CPU sandbox with fewer threads and ranks than ParEval's own runs, so they are not ParEval
leaderboard numbers.
