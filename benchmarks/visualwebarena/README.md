# VisualWebArena

VisualWebArena extends WebArena with visually grounded tasks and reference
images. This integration runs the maintained 908-task population through the
same Gym visual-browser runtime, browser-session provider, `computer_use`
action contract, and distributed agent loop used by WebVoyager and WebArena.
Only the local-site setup, task images, and VisualWebArena evaluator are
benchmark-specific.

## Prepare

From the repository root:

```bash
gym eval prepare --benchmark visualwebarena
python benchmarks/visualwebarena/prepare.py
gym env validate visualwebarena
```

The prepare command downloads the public
[`jayl940712/webarena_benchmarks`](https://github.com/jayl940712/webarena_benchmarks)
archive at commit `6a2977939b157b0ab9de7799bb089c721f1ac115`. It verifies the
source JSONL SHA-256, exactly 908 rows, and all 341 distinct local task images
before producing the model-neutral
`benchmarks/visualwebarena/data/visualwebarena.jsonl`. Source identity is
recorded in `source_lock.json`.

The first command prepares the dataset only. The second reuses the cached
source and writes a private, gitignored `benchmarks/visualwebarena/env.yaml`.
It preserves an existing configuration without overwriting it. Use `--force-env` only when replacing an
existing generated file intentionally:

```bash
python benchmarks/visualwebarena/prepare.py --force-env
```

The named validation command reads `manifest.yaml`, checks the prepared rows
and verifies the component composition. This benchmark uses agent-generated
prompts and remains `experimental: true`; the manifest does not certify scores.

To reuse an offline or shared checkout, set the root containing both
`visualwebarena.jsonl` and the `visualwebarena/` image tree:

```bash
export VISUALWEBARENA_SOURCE_ROOT=/shared/webarena_benchmarks
gym eval prepare --benchmark visualwebarena
python benchmarks/visualwebarena/prepare.py
```

Mount that root read-only at the same absolute path on every distributed
worker. The JSONL retains relative image paths below this root.
When using `--source` with a separately stored JSONL, also pass `--source-root`
if the images are not below the JSONL's parent directory. The generated
`env.yaml` uses that same image root for both the agent and resource server.

## Run

Deploy and reset the VisualWebArena site stack, export the deployment-specific
`WA_*` URLs and approved `WEBARENA_JUDGE_*` credentials, then run:

```bash
export VISUALWEBARENA_STATE_ROOT=/shared/visualwebarena-owned-deployment-state
gym env prefetch --config benchmarks/visualwebarena/env.yaml
gym env start --config benchmarks/visualwebarena/env.yaml
```

In another terminal:

```bash
python -m benchmarks.visualwebarena.run \
  --config benchmarks/visualwebarena/env.yaml \
  --input benchmarks/visualwebarena/data/visualwebarena.jsonl \
  --output-dir results/visualwebarena/clean-state-run \
  --state-root "$VISUALWEBARENA_STATE_ROOT" \
  --reset-url "$VWA_RESET_URL" \
  --status-url "$VWA_RESET_STATUS_URL" \
  --reset-token-file "$VWA_RESET_TOKEN_FILE" \
  --ca-cert "$VWA_RESET_CA_CERT" \
  --resource-health-url "$VWA_RESOURCE_BASE_URL/healthz"
```

Set `VISUALWEBARENA_STATE_ROOT` before starting the servers. It must identify
one shared directory for the owned site deployment, mounted at the same path
on the coordinator and every resource worker. Supply the deployment's HTTPS
reset/status endpoints, bearer-token file and CA certificate; the token is
read at runtime and is not written into the protocol manifest. Repeat
`--resource-health-url` for every resource worker using this site deployment.

The coordinator verifies all 908 task identities against the maintained
population before any reset. It runs 492 read-only tasks, then 407 ordinary
mutating tasks, followed by nine protected tasks in six reset epochs:
`346,678`; `345,751`; `336`; `335`; `340`; `92,602`. These are runtime row
indices; their original source IDs include `visualwebarena-604`,
`visualwebarena-680`, and `visualwebarena-753` for rows 602, 678, and 751. Row
602 renames the shared Reddit fixture account and shares the final reset epoch
with the disjoint Shopping row 92 so ordinary mutating Reddit tasks keep their
seed credentials. The coordinator resets the owned
deployment under the exclusive lease before the first ordinary wave as well
as before each protected epoch. A subset can be
selected with `--task-ids`, while `--input` must still contain the full
identity-checked population. The reference epoch numbers remain stable for
subsets. The default concurrency is one; `--concurrency` requires sufficient
isolated browser capacity.

After the initial verified reset, ordinary phases hold a shared filesystem
lease and retain their requested Gym collection concurrency. After downgrading
the exclusive reset lease, the coordinator checks its ownership record again;
if an intervening reset changed ownership, collection aborts. Before protected
epochs, the coordinator releases its
shared lease and waits for exclusive ownership. Every job sharing the site
deployment must use the same state root and cooperate with that lease; it does
not discover unrelated jobs that bypass it. Before each reset and after each
protected phase, every declared worker must report zero active, creating and
pending-cleanup sessions and browser leases. An ambiguous reset response
leads to status polling rather than another reset trigger. Every reset must
show `Reset ongoing` followed by `Ready for duty!` before tasks are dispatched,
even when the trigger returned HTTP 200/202. An immediate ready response can
belong to the prior deployment; polling continues until the actual transition
is observed or the deadline expires. Redirected control requests, service
errors and readiness timeouts abort the run.

Each coordinator invocation acquires exclusive ownership and resets before
starting, so a second run cannot inherit mutations from a completed or failed
run. Separate invocations sharing one deployment wait for existing ordinary
leases before their initial reset. Use one coordinator's collection concurrency
for parallel tasks, or separate site deployments for parallel benchmark runs.
The lease does not provide separate site snapshots to independent runs.

The coordinator attaches the audited read/write classification to task data,
so the existing resource site pool admits simultaneous readers while writers
wait for that site's readers/writers. These annotations do not alter prompts
or evaluator targets. The shared lease excludes resets, not conflicting ordinary writes. Retain the
existing site-pool writer locks and deployment isolation: `local_locks` covers
one resource-server process, so concurrent mutating shards in different
resource processes need isolated site replicas or a deployment-wide writer
scheduler. Each browser must have its own display. To shard a population
across jobs, `--stage read-only`, `--stage mutating` and `--stage protected`
permit explicit job dependencies: all read-only shards finish before writers,
and ordinary waves finish before protected epochs. Each stage reports only
its actual selected denominator. Alternatively, use one coordinator to
dispatch all phases to sufficient isolated worker capacity. Overlapping site
reset epochs with ordinary work requires independent site deployments.

The resource server independently verifies the protected task's intent,
active run/epoch lease and actual initial address/cart, classifieds, or reddit
account state before model actions. Later resets must reproduce the first
observed baseline for that site. Receipts and baseline observations live below
the private state root; rollout verifier metadata carries the receipt hash.
Direct collection of these nine tasks without their coordinator context fails
as infrastructure instead of silently grading a contaminated site.

By default `webarena_browser` sets `site_pool_mode: local_locks` and the
VisualWebArena coordinator defaults to `--lock-granularity resource` (use
`--lock-granularity site` for strict whole-site writer serialization). Under
`resource` granularity, ordinary mutating tasks that share a mutable surface
(such as Magento's shared cart/orders `shopping:cart`, the same product SKU
review, or the same fixed `program_html`/image target) serialize per replica
while independent writers run concurrently up to `max_sessions_by_site` /
`max_writers_by_site` (`shopping: 6`, `reddit: 4`, `classifieds: 6`). To
parallelize the serialized `shopping:cart` queue horizontally without
cross-task cart contamination, configure multiple Shopping replicas via
`site_replicas` or
`WA_SHOPPING_REPLICAS="http://host:7770,http://host:7771,..."` (protected
clean-state epochs remain pinned to replica `0`). Operators reproducing
unrestricted concurrent-writer schedules can still override
`site_pool_mode: unmanaged` while retaining the exclusive coordinator lease and
protected reset epochs.

The VisualWebArena profile allows three hours for session seeding within the
existing four-hour rollout deadline. Same-site writers can wait behind other
episodes before a browser is acquired; size this wait for the deployment's
queue and keep it below the overall rollout deadline.

Within one invocation, the coordinator allows up to three collection attempts
per phase (`--phase-max-attempts`; use `1` to disable additional attempts).
If Gym exits successfully but some task results are missing, it uses native
`--resume` with a fresh infrastructure-attempt budget. The same phase input,
run ID, epoch and filesystem lease remain active. Existing valid rows,
including zero scores, must remain identical; only gaps are collected. Before
a retry, all declared workers must prove cleanup and idle within the bounded
control/phase deadline. Missing native manifests, changed cached results,
invalid rows and collector-process errors abort the invocation. Each phase's
overall timeout includes its attempts and cleanup waits. Completed rows and
retry commands, logs, missing IDs and retained-row hashes stay in the phase
directory. Process-level restarts still require deployment supervision and
reconciliation of the existing run's state and recovery records.

Use a fresh output directory. Native Gym phase inputs, collector logs,
rollouts and recovery artifacts remain under it. The final merged output and
summary are written only after every requested task has exactly one valid,
unmasked result and protected tasks carry their initial-state receipts. Both
raw and full-success totals/rates are recorded with the actual denominator.
If reset readiness or worker cleanup cannot be proved after a failure, the
state root gets a `requires-recovery-<run-id>.json` record. Reconcile all such
records, the recorded workers and site ownership before starting a fresh run;
an ordinary retry does not clear them or trigger another reset.

Stop the foreground `gym env start` process with Ctrl-C after evaluation.
Each headed Chromium process owns one display and therefore permits one active
session. Scale out by launching isolated resource-server and agent processes
with the site isolation and phase barriers described above.
Run non-state-changing tasks before state-changing tasks, including tasks
that read across multiple sites. Reset the owned site deployment before a new
evaluation; serialization alone does not undo changes from an earlier task or
run. Phase classification and independent site replicas belong to deployment
orchestration, not to task-prompt rewriting.

## Runtime and evaluator boundary

The shared runtime supplies screenshots, headed Chromium, PyAutoGUI-backed
actions, lifecycle handling, artifacts, and browser-session acquisition. The
`webarena_browser` resource adds site login and URL substitution. This stacked
PR adds VisualWebArena's input-image materialization and pinned evaluator,
including fuzzy-image dependencies and before/after collision snapshots.

Prepared rows do not contain model prompts or tool schemas. The default config
selects the Nano Omni policy adapter; another compatible policy can replace
that adapter while retaining the same task population and environment. Model
and runtime results are comparable only when the source lock, site snapshot,
viewport, action profile, evaluator, and judge configuration also match.

The Nano Omni composition uses 100 steps, three recent browser screenshots,
uncapped `scroll_amount` (`max_scroll_amount: null`, executed through the
timeout-bounded scroll subprocess), `nano_omni_stop_at_step_budget: true`
(disabling thinking on the final two turns and ending with
`terminate(status="failure", answer="")` without fabricating `"N/A"`), and no
additional request-level output-token cap. Context exhaustion and terminal
action errors end interaction but still invoke the evaluator on the live state
before closing the browser. Model tool arguments are not repaired. Both
task-image readers allow 32 MiB, including the maintained task image that
exceeds the previous 25 MiB default; input images are not resized to work
around that limit. Run records must retain the actual stop behavior, scroll
limit, site pool mode, and template options alongside the clean-state schedule.
Historical scores retain their original configurations.

## Concurrency and multi-replica architecture evolution

The clean-state execution architecture evolved across five stages to eliminate
serial write bottlenecks while preserving single-site evaluation semantics:

```text
+---------------------------------------------------------------------------------------------------+
| Gen 0: Static per-site collectors                                                                 |
|   [3 serial collectors: Shopping / Reddit / Classifieds] --> [1xS + 1xR + 1xC single stack]       |
|   - Bottleneck: read-only tasks capped at 3-way concurrency; Shopping serialized end-to-end       |
|   - Observed wall time: ~33h (VisualWebArena) / 16.3h (WebArena)                                  |
+-------------------------------------------------+-------------------------------------------------+
                                                  v
+---------------------------------------------------------------------------------------------------+
| Gen 1: Clean-state wave barrier + coarse whole-site local_locks                                   |
|   [32 browsers]                                                                                   |
|     |-- Wave 1 read-only (492) : 32-way parallel (~1.6h)                                          |
|     |-- Wave 2 mutating  (408) : 1 writer/site (Shopping tail leaves 31/32 browsers idle)         |
|     +-- Wave 3 protected (8)   : 6 exclusive reset epochs                                         |
|   - Bottlenecks: mutating hit 16h phase timeout (~20h total); single Shopping wishlist crossed    |
|     Magento's 50-item pagination limit; default max_scroll_amount=50 truncated 22 tasks           |
+-------------------------------------------------+-------------------------------------------------+
                                                  v
+---------------------------------------------------------------------------------------------------+
| Gen 2: Fine-grained resource locks + native site_replicas + Chromium reuse                        |
|   [64 browsers] --> [LocalSiteLockPool: shopping:cart / per-SKU / per-URL + caps {6,4,6}]         |
|                      - _scoped_site_env() binds per-session replica URLs into evaluator/snapshots |
|                      - Uncapped scroll, verified Reddit auth, Task 602 isolated in Epoch 6        |
|                     --> [8x Shopping + 2x Reddit + 2x Classifieds + 1x Wikipedia]                 |
|   - Verified 908/908 speedup: ~20h -> 4h 19m (mutating ~18-20h -> 105m, ~11x faster) with         |
|     +2.21pp accuracy recovery (0 invalid_tool_arguments, wishlist sharded below 50 items/replica) |
|   - Remaining bottleneck found: Task 643 clicked unreachable external links (138s TCP SYN timeout |
|     per click), stalling the read-only wave barrier for 108m                                      |
+-------------------------------------------------+-------------------------------------------------+
                                                  v
+---------------------------------------------------------------------------------------------------+
| Gen 3: High-concurrency stress exploration (external blocking + 16x Shopping / 64 browsers)       |
|   + block_external_hosts=True (Task 643: 108m/0.0 -> 17 steps/1.0; read-only ~87m)                |
|   + Site/lock-interleaved dispatch + decoupled reader/writer caps {12,16,16}                      |
|   + Missing-DOM TypeError in lambda: program_html locators (Task 354) treated as valid 0.0 miss   |
|   - Stress-test finding on 24 mutable containers + 64 browsers on one host:                       |
|       Peak 117 simultaneous write locks ran mutating 397/407 in 75m (~15x), but CPU contention    |
|       spiked login retries 9.4x (29 -> 274) and delayed Magento's async header ("Welcome ...")    |
|       until after step-0 screenshot, shifting "My Account" 200px left so step-0 clicks hit        |
|       "Sign Out" (self-logout on tasks 338/339/347 and lower Shopping accuracy)                   |
+-------------------------------------------------+-------------------------------------------------+
                                                  v
+---------------------------------------------------------------------------------------------------+
| Gen 4 (Current): Zero-regression high-throughput architecture                                     |
|                                                                                                   |
|   benchmarks/visualwebarena/run.py (LPT + site/lock-interleaved dispatch)                         |
|     |-- Wave 1 read-only (492) : lock-free reads bounded by max_sessions_by_site={6,4,6}          |
|     |-- Wave 2 mutating  (407) : fine-grained locks (shopping:cart / sku / program_html:key)      |
|     +-- Wave 3 protected (9)   : 6 exclusive reset epochs pinned to replica 0                     |
|                 |                                                                                 |
|                 v                                                                                 |
|   WebSessionManager + LocalSiteLockPool (atomic least-loaded conflict-free replica selection)     |
|                 |  SiteLease.metadata["site_urls"] -> task_kwargs["site_url_overrides"]           |
|        +--------+----------------------------------+                                              |
|        v                                           v                                              |
|   WebArenaBrowserDriver (reused Chromium)     WebArenaTaskEvaluator                               |
|   - block_external_hosts=True (138s->0.01s)   - _scoped_site_env(site_urls) per leased replica    |
|   - login_sites() per replica + Reddit check  - before/after snapshots bound to leased replica    |
|   - _after_start_navigation() networkidle(5s) - lambda: null-DOM TypeError -> valid 0.0 miss      |
|     prevents Magento async header shift                                                           |
|        +--------+----------------------------------+                                              |
|                 v                                                                                 |
|   Balanced multi-replica site pool (e.g. 8x Shopping + 2x Reddit + 2x Classifieds + 1x Wiki)      |
+---------------------------------------------------------------------------------------------------+
```

