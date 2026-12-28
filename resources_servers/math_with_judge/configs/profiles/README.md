# Math harness sandbox images

The Environment Server lends each agent a fresh sandbox for its harness and tools. Its only allowed network destination is the Gym Model Server host. Keep the agent, Resources Server and Gym Head Server on loopback, and expose the Model Server on an address the sandbox can reach. After the agent closes, Math-Verify grades the answer in a dedicated network-disabled sandbox using the Resources Server's grader image and working directory.

Use a deployment that enforces OpenSandbox policies at the packet level, as the provider config assumes (`networking.enforces_network_policy: true`). Set `OPENSANDBOX_DOMAIN` and `OPENSANDBOX_API_KEY`. Set `MATH_HARNESS_SANDBOX_IMAGE` to an image available to that deployment. The image must have a writable `/workspace`, Bash, standard Linux tools and Python for the task's calculations. Prepare dependencies at image build time or use the harness's host-side uploader. Start the environment and collect the `example.jsonl` from its README.

| Math environment | Agent image and setup |
| --- | --- |
| Claude Code | The Agent Server uploads its pinned Claude Code 2.1.108 binary. Include Bash, gzip and coreutils in the image. |
| Cline | Bake Cline 3.0.55 into `/tmp/nemo-gym-cline-runtime-3.0.55` on glibc Linux with [the installer](../../../../responses_api_agents/cline_agent/install_cline_runtime.sh) and the matching x64/arm64 SHA-512 values from [the adapter](../../../../responses_api_agents/cline_agent/sandbox.py). Preserve the directory, including its ready marker, in the running container. |
| Codex | Run `bash install_codex_runtime.sh /opt/codex-runtime 0.144.4` during image build. [Codex installer](../../../../responses_api_agents/codex_agent/install_codex_runtime.sh) |
| Hermes | The Agent Server stages the locked Hermes runtime. For glibc Linux use glibc 2.28 or newer and include Bash and tar with gzip. [Hermes runtime requirements](../../../../responses_api_agents/hermes_agent/README.md) |
| KiloCode | Run `bash install_kilo_runtime.sh /opt/kilo-runtime 7.4.15` during image build. The agent checks Node 22.19.0 and Kilo 7.4.15 before activating. [Kilo installer](../../../../responses_api_agents/kilocode_agent/install_kilo_runtime.sh) |
| OpenClaw | The Agent Server uploads its OpenClaw 2026.11.5 runtime. Use glibc Linux with Bash, tar, gzip and the system libraries required by the bundled Node. [OpenClaw runtime](../../../../responses_api_agents/openclaw_agent/sandbox_runtime.py) |
| OpenCode | Build or reuse the [OpenCode offline science image](../../../../responses_api_agents/opencode_sandboxed_agent/offline_science_image). The recipe verifies its pinned OpenCode 1.17.11 binary at `/usr/local/bin/opencode`. |
| Pi | Build or reuse the [Pi offline science image](../../../../responses_api_agents/pi_sandboxed_agent/offline_science_image). It supplies Node and Pi 1.5.2 under `/opt/node` and `/opt/pi`. |
| Prime Agent | During image preparation, seed a Prime Agent 0.7.0 session in a clean glibc Linux build container using the [native runtime installer](../../../../responses_api_agents/prime_agent/sandbox.py). Include its complete `/tmp/nemo-gym-prime-runtime-0.7.0-node-22.23.2` in the published image. At seed, Prime checks the locked profile, CLI version and IPython kernel imports. A deployment that mounts an empty `/tmp` must restore the baked runtime there before seed. |

APEX Shortlist uses its existing agent-owned offline science images. Its native [OpenCode](../../../../benchmarks/apex_shortlist/opencode.yaml) and [Pi](../../../../benchmarks/apex_shortlist/pi.yaml) presets require the session to return its own sandbox ID, and allocate a separate Math-Verify sandbox for scoring.
