# SaaS v1.1 with OpenSandbox apps

Run the **OpenCode + browser-use MCP agent** against episode-owned SaaS app
services on an OpenSandbox deployment. The same flat Gym JSONL and configuration
work from x86 and ARM clients. App images match the **sandbox service** architecture;
the worker's Python, OpenCode and Chromium binaries match the **client** architecture.
The NeMo-RL trainer and GPU inference images also remain architecture-specific.
Sandbox control runs in Gym's interpreter, while the browser worker retains its
separate Browser-Use/MCP lock. The controller interpreter defaults to the running
Gym agent's Python; `opensandbox_controller_python` can bind another prepared Gym
interpreter. Every admitted node must expose that same path.

This backend follows the Sandbox API used by
[`pdf_analyst_qa`](../../resources_servers/pdf_analyst_qa/README.md), and uses
Gym's `AsyncSandboxCompose` for service lifecycles. It requires no Docker daemon,
Enroot app images, nested container privileges, Harbor task conversion, or
NeMo-RL source edits on the client cluster. The existing Enroot backend remains
the default outside these opt-in configurations.

## Execution and scoring

Gym and the agent/browser run on the client cluster. Each app service runs in
an OpenSandbox instance. A local HTTP/WebSocket proxy exposes the original
episode-local app origins, adds provider-required routing headers only upstream,
and does not replay app mutations on transport errors. Model calls stay on the
existing Gym model/capture route; the sandbox service needs no callback into a
private Slurm model endpoint.

Evaluation invokes the unchanged task `verify.py` while its app services are
still running. The episode-local Docker compatibility transport routes reader
`exec` and file-copy operations to the owned sandbox only. GRPO stops the apps
after the actor completes and scores retained evidence with the frozen-rubric
LLM judge. Judge credentials and rubrics are not passed to the actor. GRPO keeps
compaction, pruning, history rewriting and SDK retries disabled.

Native readers requiring interactive terminals, directory-copy semantics or
arbitrary Docker lifecycle commands are refused rather than silently emulated.
Direct database TCP connections are not forwarded by the HTTP proxy; readers
must use their original in-container command path. Qualify each app's real
grader before declaring full-benchmark coverage. A native read or judge outage
must remain masked; an actual incomplete task may receive an unmasked zero.

Every sandbox carries an exact episode ownership label. Normal cleanup stops
the service collection; parent cancellation also sweeps that episode's inventory,
including partially provisioned services. A renewable lease longer than the
sandbox readiness budget bounds
survival after an abrupt worker loss. These mechanisms require live fault
qualification before production use.

## Credentials and preflight

Keep credentials in a private external JSON file, not in the checkout, YAML,
Slurm command arguments, or an artifact archive:

```json
{"url": "https://YOUR_OPENSANDBOX_SERVICE", "api_key": "YOUR_PRIVATE_API_KEY"}
```

Set `SAAS_OPENSANDBOX_SECRET_FILE` to its path and protect the file with mode 0600.
The API key is loaded into the app provider in memory. TLS verification is enabled.
Install the component's locked dependencies, including Gym's `sandbox` extra,
in the Gym controller interpreter; keep the browser worker lock separate.

Run on the actual client node type before allocating model GPUs:

```bash
python -m benchmarks.saas_bench_v11.check_opensandbox \
  --secret-file "$SAAS_OPENSANDBOX_SECRET_FILE" \
  --output "$FRESH_RUN/opensandbox-preflight.json"
```

This checks authenticated lifecycle access. Service endpoints, inter-service
networking, image pulls and storage still require an app smoke. A connection
timeout before TLS does not establish that credentials are invalid.

## Publish and admit images

The source `.sqsh` files cannot be supplied as OCI registry images. Publish the
original admitted v1.1 Docker archives to a registry that the sandbox deployment
can pull. The helper verifies source archive hashes and image config identities,
then checks the published config digest and records immutable registry digests:

```bash
python -m benchmarks.saas_bench_v11.publish_sandbox_images \
  --image-map "$V11_ADMITTED_IMAGES/image-map.json" \
  --archives "$V11_DOCKER_ARCHIVES" \
  --registry-prefix YOUR_REGISTRY/YOUR_NAMESPACE/saas-v11 \
  --authfile "$PRIVATE_REGISTRY_AUTHFILE" \
  --aliases mw-watcharr:latest mw-siyuan:latest mw-recipya:latest \
  --output "$FRESH_ASSETS/oci-images.json"
```

This requires `skopeo`. `--inventory-only` validates source assets without
publishing; its output is deliberately rejected for runtime admission.
`--aliases` can restrict an initial smoke to specific app images. It does not
establish coverage for other apps. The helper preserves the original app payload
and records its image launch metadata instead of assuming every image has the
same entrypoint.

The example selects all-in-one apps for the initial smoke. Include
`mw-opnform:latest` for a four-prompt pilot subset spanning Watcharr, OpnForm,
SiYuan and Recipya. For the full
release, omit `--aliases` and supply `--auxiliary-manifest` when the source map
has SQSH-only database inputs. The source SVG map has no Docker archive/config
identity for `postgres:13-alpine` and `redis:7-alpine`. Their OCI metadata and
digests must be supplied and qualified separately; the helper refuses to guess
or claim those images were copied from their historical SQSH files.

Prepare fresh code/data bundles; existing bundles and campaigns are never edited:

```bash
python -m benchmarks.saas_bench_v11.prepare \
  --data-dir "$V11_RELEASE_DATA" \
  --opensandbox-images "$FRESH_ASSETS/oci-images.json" \
  --task-selector "media_033 media_066 media_006" \
  --bundle-root "$FRESH_RUN/eval-runtime" \
  --output-fpath "$FRESH_RUN/eval.jsonl"
```

For training, add `--purpose grpo --training-tasks "$PILOT_RELEASE/pilot_tasks"`
and use separate bundle/JSONL destinations. Then run
[`prepare_pilot.py`](prepare_pilot.py) as described in the
[dataset handoff](grpo-dataset-handoff.md) to bind the frozen rubrics and routes.

Compose apps need the deployment's shared-storage mapping in
`opensandbox_shared_storage`. Ask the service operator for that mapping; a path
on Slurm's Lustre filesystem is not automatically visible in AWS. Registry pulls
and image bootstrap must support the app's user, shell and runtime requirements.
The e-label launch explicitly enforces its original nofile limit and fails if
the deployment cannot provide it.

## Evaluation and GRPO

Use [`opensandbox.yaml`](opensandbox.yaml) for experimental evaluation
(128K context / 32K output), or
[`opensandbox-legacy.yaml`](opensandbox-legacy.yaml) for the legacy actor profile
(64K / 16K). Both use the same OpenCode + browser-use MCP agent and native task
graders. The launcher remains 64K / 16K with compaction off.

Set the existing model, worker, browser, cache, run, prepared-runtime and dataset
bindings from the [evaluation README](README.md), plus the sandbox secret path.
Local Enroot helper/image bindings are not needed by this backend. Keep all
caches and outputs in project directories. A node-local Unix socket directory
under `/tmp` carries verifier IPC; it stores no credentials or retained data.

Retain Slurm and the pinned NeMo-RL `ray.sub` launch procedure in the
[training handoff](grpo-agent-handoff.md), selecting
[`grpo/sync-opensandbox.yaml`](grpo/sync-opensandbox.yaml) for the synchronous
smoke. It inherits four prompts, two generations, two updates and the full-batch
guard. [`grpo/sync-opensandbox-legacy.yaml`](grpo/sync-opensandbox-legacy.yaml)
selects matching 64K/16K actor and learner budgets for the legacy profile.
[`grpo/async-opensandbox.yaml`](grpo/async-opensandbox.yaml) similarly
selects the app backend for the asynchronous recipe; an async optimizer smoke
is a separate qualification. Use
[`grpo/async-opensandbox-legacy.yaml`](grpo/async-opensandbox-legacy.yaml)
for the asynchronous recipe with the 64K/16K profile.

Admission order: authenticated preflight; source/image and config validation;
app startup, login, native grader and teardown; a bounded real-model evaluation;
captured/judged rollout; then the two-update synchronous GRPO smoke. Preserve
per-rollout rewards, masks, actor response IDs and judge failures. Do not claim
training success from app readiness or a scored rollout alone.

## Capacity

Quota counts sandbox **instances**, rather than completed tasks or HTTP calls.
An all-in-one app normally needs one instance. A Compose app needs each service
and may need a temporary volume helper. Multiply by the concurrently active
rollouts, including any async overlap. A quota of 32 is sufficient for the
eight-rollout single-app smoke when its selected apps each need one instance;
it is not a guarantee for every multi-service batch. Startup/replacement and
other evaluations sharing the API key also consume the service's quota.

## Qualification status

This backend is under qualification. Offline planning and transport tests are
distinct from live service, model-evaluation and optimizer evidence. Publish
the exact source revision, image manifest, service-side capabilities and receipts
for each qualified client architecture. Do not reuse the earlier Enroot or ARM
smoke results as evidence for this backend.
