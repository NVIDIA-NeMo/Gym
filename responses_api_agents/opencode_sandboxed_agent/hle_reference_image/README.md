# HLE-Diamond reference sandbox image

The code sandbox that upstream's with-tools protocol prescribes, with OpenCode added as the harness:
Python 3.11.16, a shell, the twelve pinned packages of upstream's `requirements-tools.txt`, the
OpenCode binary, and nothing else. It replaces the
[offline scientific image](../offline_science_image/README.md) (Python 3.13, SageMath, Lean/Mathlib,
solvers, OCR) for `benchmarks/hle_diamond/opencode_reference.yaml` (Tavily tools),
`benchmarks/hle_diamond/opencode_hle_tools.yaml` (upstream's `web_search` and `web_fetch`, 728 text rows) and
`benchmarks/hle_diamond/opencode_hle_tools_full.yaml` (the same tools over all 1000 rows), whose README
carries the fidelity table of what the presets match and still do not reproduce.

This directory also builds the image targets for Pi, OpenCode 2, Codex and a harness-free image (sections
below); it lives under `opencode_sandboxed_agent` because the OpenCode image was its first target.

**Protocol source.** [`centerforaisafety/hle`](https://github.com/centerforaisafety/hle) at commit
`22ed3074b1e7b134bcbc09028d0ba320839b0655`: <!-- pragma: allowlist secret -->

| Upstream file | SHA-256 of the snapshot | Used as |
| --- | --- | --- |
| `docs/evaluation-with-tools.md` | `3852a7f7008ceb27e9aec97f223436acbecdc9a4bc22cd63de54e5f0d49d9cab` <!-- pragma: allowlist secret --> | section 1 (no direct internet) is the preset's `network_access: model_and_tools`; section 2 (Python 3.11.16, pinned requirements, no specialist solvers, chess engines, OCR or task libraries) is this image |
| `docs/requirements-tools.txt` | `c1c626beb8f2fab11609f6ed41a2721d9acd139554d6ce3c8c83f52a49797068` <!-- pragma: allowlist secret --> | [`requirements-tools.txt`](requirements-tools.txt), copied verbatim; `tests/test_hle_reference_image.py` pins the hash |

Build from this directory (needs network access for the pinned downloads; the sandbox performs none):

```sh
docker build --platform linux/amd64 -t gym-opencode-hle-reference:local .
```

## Contents

| Layer | Pin | Why |
| --- | --- | --- |
| `python:3.11.16-slim-bookworm` | image index digest in the Dockerfile | upstream's interpreter version; Debian packages come from the dated snapshot `20260916T000000Z` |
| `requirements-tools.txt` | upstream's text, verbatim | the twelve direct requirements at upstream's versions |
| `requirements.lock` | resolved from it for CPython 3.11.16 / linux x86_64 with artifact hashes | the 22 transitive dependencies, installed with `--require-hashes` so a rebuild cannot drift |
| OpenCode 1.17.11 | release tarball URL and SHA-256, identical to the science image | the harness |
| `@opencode-ai/plugin` 1.17.11 | `opencode/package-lock.json`, identical to the science image, installed with `npm ci` at build time into `/root/.config/opencode` | OpenCode's plugin dependency, preinstalled so the sandbox never fetches it; Node is a build stage only |
| `ripgrep` | Debian bookworm (13.0.0) | OpenCode's `glob` and `grep` tools call `rg` and otherwise try to download it, which the reference network policy forbids |

Nothing else: no SageMath, Lean/Mathlib, Z3, RDKit, OCR, chess engines, compilers, `git`, `curl` or
Node in the final image. `pip`, `setuptools` and `wheel` are the base image's own and have no network
to use: they are neutralised by the sandbox network policy, not removed, so a run on a provider without
one (the local Docker override) can install packages and is not protocol-grade. Provenance is kept under `/opt/image-provenance/` (`requirements-tools.txt`,
`requirements.lock`, `python-installed.txt` from `pip freeze`, `debian-installed.txt`). No
credentials, benchmark rows or reference answers are included; network policy is the sandbox
caller's, not the image's.

## Offline verification

Run on 2026-10-26 against the local build (image id `sha256:84c8bbd2357d96f8c388151ecc3ed4a95e9ae5d422b71adc0f909a1e4b4e1b9e`, <!-- pragma: allowlist secret -->
785 MB, `docker run --rm --network=none`):

- `python --version` printed `Python 3.11.16`; `opencode --version` printed `1.17.11`.
- `pip freeze` listed exactly the 34 distributions of `requirements.lock` at the locked versions: the
  twelve upstream pins (`matplotlib==3.11.2`, `mpmath==1.3.0`, `networkx==3.6.1`, `numpy==2.4.6`,
  `pandas==3.0.6`, `pillow==12.3.0`, `PyYAML==6.0.3`, `requests==2.34.2`, `scikit-learn==1.9.1`,
  `scipy==1.17.1`, `statsmodels==0.15.0`, `sympy==1.14.0`) and their 22 dependencies; `pip`,
  `setuptools` and `wheel` are the only other distributions (`pip list`).
- `which sage lean lake z3 stockfish tesseract gcc node npm curl git` found nothing; importing `z3`,
  `rdkit`, `sage`, `chess`, `pytesseract`, `cv2`, `torch`, `jax`, `pysat` and `cvxpy` fails.
- `which opencode rg bash python3` gave `/usr/local/bin/opencode`, `/usr/bin/rg`, `/usr/bin/bash`,
  `/usr/local/bin/python3`; the twelve packages import.
- `urllib.request.urlopen("https://example.com")` fails (`URLError`) under `--network=none`. This
  proves only the Docker flag: egress enforcement for a run comes from the sandbox provider's
  network policy (see the gate below).

## Pi target

`docker build --platform linux/amd64 --target pi -t gym-pi-hle-reference:local .` builds the same
upstream Python environment with Pi instead of OpenCode, for `benchmarks/hle_diamond/pi_hle_tools.yaml`.
A build without `--target` still produces the OpenCode image above, unchanged.

| Layer | Pin | Why |
| --- | --- | --- |
| Node 22.23.2 at `/opt/node` | the release tarball and SHA-256 of the Dockerfile's `node` build stage, which also runs npm for the OpenCode plugin and Codex stages | Pi runs on Node; `pi_agent` calls it by absolute path, so it is not on `PATH` |
| Pi at `/opt/pi` | [`pi/package-lock.json`](pi/package-lock.json), identical to `../../pi_sandboxed_agent/offline_science_image`, installed with `npm ci --ignore-scripts` | the harness, at the preset's `sandbox_runtime_dir` (`/opt`); the build checks its version |

It has no OpenCode binary, no OpenCode plugin directory and no `ripgrep`. Unlike the OpenCode image it
does carry Node in the final image, which upstream's environment does not have. The `OPENCODE_DISABLE_*`
environment variables of the shared base stage are present and unused.

Offline verification, run on 2026-11-26 against the local build (image id
`sha256:02d69758403e5d8bea55b89d5deb968dc988e88a1ceabe90868e35ac9414b5a0`, <!-- pragma: allowlist secret -->
869 MB, `docker run --rm --network=none`):

- `python --version` printed `Python 3.11.16`; Pi's `cli.js --version` under `/opt/node/bin/node` printed
  `1.5.2`; `node --version` printed `v22.23.2`.
- `pip freeze` listed exactly the 34 distributions of `requirements.lock`; the twelve packages import.
- None of `node npm npx pi opencode rg sage lean z3 stockfish tesseract gcc curl git wget` is on `PATH`.

The OpenSandbox section below applies to this target as well.

## OpenCode 2 target

`docker build --platform linux/amd64 --target opencode2 -t gym-opencode2-hle-reference:local .` builds the
same environment with the OpenCode 2.3.2 release binary at `/usr/local/bin/opencode-2.3.2`, for
`benchmarks/hle_diamond/opencode2_hle_tools.yaml`. The tarball is the `x64-baseline` asset, checked against
the digest `opencode_agent/runtime.py` pins; `ripgrep` is added as in the OpenCode 1 image. It has no
OpenCode 1 binary and no plugin directory. The build also checks the installed binary against the SHA-256
that the preset passes as `sandbox_executable_sha256`, and a test holds the two values equal.

Offline verification, run on 2026-11-26 against the local build (image id
`sha256:3772a22e528a18c8d87a0dea8c2da9d034eaabe82b47fb5a54d7cc12a551f592`, <!-- pragma: allowlist secret -->
825 MB, `docker run --rm --network=none`): `opencode-2.3.2 --version` printed `opencode v2.3.2`;
`python --version` printed `Python 3.11.16`; `pip freeze` listed exactly the 34 distributions of
`requirements.lock`; none of `node npm curl git gcc opencode` is on `PATH`.

The OpenSandbox section below applies to this target as well.

## Codex target

`docker build --platform linux/amd64 --target codex -t gym-codex-hle-reference:local .` builds the same
environment with Codex CLI 0.144.4 for `benchmarks/hle_diamond/codex_hle_tools.yaml`. The CLI is installed
with `npm ci --ignore-scripts` from the lock in `codex/` (its binary comes as a platform package), laid out
as `codex_agent`'s `sandbox_runtime_dir` expects: `/opt/codex-runtime/node` and `/opt/codex-runtime/codex`.
Node stays off `PATH`.

This is not the route `codex_agent/README.md` documents for building the runtime into an image, which is
`bash install_codex_runtime.sh <dir> <codex_version>`:

| | `install_codex_runtime.sh` | this target |
| --- | --- | --- |
| Node | 22.19.0, checked against the `SHASUMS256.txt` it downloads | 22.23.2, the `node` build stage's release, checked against the SHA-256 in the Dockerfile |
| Codex install | `npm install @openai/codex@<version>`, no lockfile, install scripts not disabled | `npm ci --ignore-scripts --omit=dev` from [`codex/package-lock.json`](codex/package-lock.json), every package fixed by its integrity hash |
| Runtime directory | `node/`, `codex/`, plus the installer's `home/`, `cache/`, `install.lock` and `ready` | `node/` and `codex/` only |

With `sandbox_runtime_dir` set, `codex_agent` does not run the installer: it runs the directory's
`codex.js --version` under its `node/bin/node` and requires `codex-cli <codex_version>`, here 0.144.4.
Codex 0.144.4 on Node 22.23.2 has passed that check at build time and in one benchmark row (OpenSandbox
cell runs, below). It has not been compared with a runtime built by the installer on Node 22.19.0.

Offline verification, run on 2026-12-04 against the local build (image id
`sha256:beb4bf637b0efa52c26bf3ecac3a75aa58a1e040bb85749c75f7145bfb11b431`, <!-- pragma: allowlist secret -->
1.11 GB, `docker run --rm --network=none`): the CLI's `--version` printed `codex-cli 0.144.4`;
`python --version` printed `Python 3.11.16`; `pip freeze` listed 34 distributions, the count of
`requirements.lock`; none of `node npm codex curl git gcc opencode rg` is on `PATH`; and no text file in
the image names the benchmark. The build of 2026-11-30 (image id
`sha256:567884207f1c95429f522ed92e90b44810212f8c9bd9b59ce2ffcf1234cc26ca`) differed only in <!-- pragma: allowlist secret -->
the `name` field of `codex/package.json` and its lock, which named the benchmark where the model's shell
could read it; the field now carries the neutral name the Pi target uses.

The OpenSandbox section below applies to this target as well.

## Bare target

`docker build --platform linux/amd64 --target bare -t gym-hle-reference-bare:local .` builds upstream's
Python environment with no harness at all, for `benchmarks/hle_diamond/hermes_hle_tools.yaml` and
`benchmarks/hle_diamond/openclaw_hle_tools.yaml`: `hermes_agent` and `openclaw_agent` upload their own
runtime into the sandbox. It adds nothing to the base image but the locked
Python packages and the provenance files.

Offline verification, run on 2026-11-26 against the local build (image id
`sha256:91775e930f493612a29b5e7dfe22def95e0191ccb2919cbb815d7c7fa9c3ca70`, <!-- pragma: allowlist secret -->
558 MB, `docker run --rm --network=none`): `python --version` printed `Python 3.11.16`; `pip freeze`
listed exactly the 34 distributions of `requirements.lock`; none of
`node npm opencode rg pi curl git gcc sage lean z3` is on `PATH`.

The OpenSandbox section below applies to this target as well.

## Rebuild check

On 2026-12-03 the Dockerfile gained the shared `node` build stage (the Pi and Codex stages no longer
start from the OpenCode plugin stage) and the OpenCode 2 binary digest check. All five targets were then
rebuilt on the machine that holds the layer cache of the builds above, and each kept the image id it had
then. A build without that cache was not tried. The Codex target was rebuilt once more on 2026-12-04 for
the package name (Codex target, above); the other four ids are unchanged.

## Refreshing the lock

Resolve deliberately, commit the lock, rebuild and re-run the checks above. `--no-config` keeps the
resolution independent of Gym's repository-level `uv` settings:

```sh
uv --no-config pip compile requirements-tools.txt --python-version 3.11.16 \
  --python-platform x86_64-unknown-linux-gnu --generate-hashes --no-header \
  --output-file requirements.lock
```

When upstream changes `requirements-tools.txt`, copy the new file verbatim, update the SHA-256 in
this README and in `tests/test_hle_reference_image.py`, and re-resolve the lock.

## OpenSandbox

Each target has run one benchmark row in an OpenSandbox sandbox with `network_access: model_and_tools`
enforced, pulled by digest from a private registry (2026-11-26 and 2026-11-30; see OpenSandbox cell runs
in the [benchmark README](../../../benchmarks/hle_diamond/README.md#opensandbox-cell-runs)). In the same
cell a direct fetch from the sandbox was blocked while the tool servers stayed reachable.

Still open: no run beyond one row per target exists, so no number from this image is protocol-grade yet.
On the local Docker provider egress is not restricted; that path needs the acknowledged
`sandbox_docker_local.yaml` form. Select a pushed image by its immutable digest through the preset's image
environment variable (for example `OPENCODE_REFERENCE_SANDBOX_IMAGE`).
