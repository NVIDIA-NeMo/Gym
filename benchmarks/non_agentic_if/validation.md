# Non-Agentic IF review audit

This audit covers the 19 inline threads and the task schema question in
[Agentic IF onboarding #5013](https://github.com/NVIDIA-NeMo/Gym/pull/5013),
plus the lifecycle review and delivery checks in
[the stock-client follow-up #6160](https://github.com/NVIDIA-NeMo/Gym/pull/6160).

## Onboarding review

| Reviewer finding | Non-Agentic IF evidence |
|---|---|
| [1. Internal bug reference](https://github.com/NVIDIA-NeMo/Gym/pull/5013#discussion_r4365234608) | The benchmark configuration contains no internal bug references. |
| [2. Configuration instead of environment variables](https://github.com/NVIDIA-NeMo/Gym/pull/5013#discussion_r4365236523) | Gym resolves policy settings through its standard CLI and Hydra configuration. EFB binds its deployed endpoint per recipe. Environment variables supply the selected judge profile, key, and private storage paths. |
| [3. Standard evaluation command](https://github.com/NVIDIA-NeMo/Gym/pull/5013#discussion_r4365250221) | `gym eval run --benchmark non_agentic_if` invokes the configured rollout driver. Synthetic checks exercise the normal CLI. |
| [4. Development-only resource documentation](https://github.com/NVIDIA-NeMo/Gym/pull/5013#discussion_r4365254719) | The Resources Server links to the benchmark runbook for preparation, evaluation and recovery. |
| [5. Shared packaging and lint overrides](https://github.com/NVIDIA-NeMo/Gym/pull/5013#discussion_r4365256771) | The integration uses the existing Gym package and lint rules. The Resources Server declares its own lock and schema validation dependency. |
| [6. Private collation files](https://github.com/NVIDIA-NeMo/Gym/pull/5013#discussion_r4365367363) | The whole prepared-data directory points outside Git. Collated rows contain a task identifier and empty input. Exact requests stay in the verified private cache. |
| [7. Provider conversation context](https://github.com/NVIDIA-NeMo/Gym/pull/5013#discussion_r4365367370) | The rollout driver checks a closed set of frozen Chat fields and the exact message digest. Tests reject conversation IDs, previous response IDs, prompt and instruction overrides, and tool grants. The driver also rejects Model Server `extra_body` overrides. |
| [8. Materialized input inventory](https://github.com/NVIDIA-NeMo/Gym/pull/5013#discussion_r4365367371) | The driver writes one mode-0600 inventory row per selected task before dispatch, checks it on resume, and refuses a changed inventory. Synthetic run health verified one expected task and zero missing. |
| [9. Reaggregation loses benchmark metrics](https://github.com/NVIDIA-NeMo/Gym/pull/5013#discussion_r4384188732) | Initial collection and `gym eval aggregate` both use the shipped environment to forward metrics to the Resources Server. Synthetic tests reconcile pass, fail, unscored and unattempted counts and leave complete accuracy null for partial coverage. |
| [10. Real-task reward evidence](https://github.com/NVIDIA-NeMo/Gym/pull/5013#discussion_r4384188737) | The runbook records the historical GLM-5.3 profile with 256 passes and 315 failures across 571 scored cases. The [deployed smoke results](README.md#real-rollout-results) report five real generations and six criterion decisions separately. |
| [11. Frozen policy provenance](https://github.com/NVIDIA-NeMo/Gym/pull/5013#discussion_r4384188743) | The public manifest pins the private release and its policy artifacts by hash. The release records the historical generation and scoring manifest hashes. Runtime code implements the contract in Gym. |
| [12. Published discovery](https://github.com/NVIDIA-NeMo/Gym/pull/5013#discussion_r4384188750) | The Gym environment catalog links to the runbook and records the benchmark's private, development-exposed, evaluation-only status. |
| [13. Policy endpoint and model precedence](https://github.com/NVIDIA-NeMo/Gym/pull/5013#discussion_r4407411778) | The benchmark has no competing endpoint alias. The driver checks the resolved endpoint and served model, and binds them to the run. EFB's configuration resolves to its deployed GLM endpoint. |
| [14. Modifying the shared legacy relay](https://github.com/NVIDIA-NeMo/Gym/pull/5013#discussion_r4407411783) | The unmodified single_agent_turn_legacy environment handles /run and forwards verification and aggregation to the benchmark Resources Server. |
| [15. Transport failures advance delivery](https://github.com/NVIDIA-NeMo/Gym/pull/5013#discussion_r4407411795) | A verified local connection failure resumes the same cap. An ambiguous dispatch stops for reconciliation. A valid terminal SSE event survives an HTTP body error. |
| [16. Judge access failures spend policy or grading attempts](https://github.com/NVIDIA-NeMo/Gym/pull/5013#discussion_r4407411801) | Judge access is checked before generation. Hub access denials stop the run and preserve the saved policy answer. Non-2xx replies are outside the grading budget, with a separate bound on transport retries. Tests recover after four denied requests. |
| [17. Handwritten aggregate artifact](https://github.com/NVIDIA-NeMo/Gym/pull/5013#discussion_r4407411806) | Both commands use Gym aggregation with its standard group and reward statistics. The CLI synthetic run reproduced the full aggregate artifact. |
| [18. Cached equality depends on fresh observations](https://github.com/NVIDIA-NeMo/Gym/pull/5013#discussion_r4486927970) | Completed resume checks the saved task, run, result, and selected receipt digests. Tests reject an edited reward and corrupted upstream bytes. Completed resume performs no additional policy or judge dispatch. |
| [19. Capture identity reused across retries](https://github.com/NVIDIA-NeMo/Gym/pull/5013#discussion_r4486927979) | Upstream captures are content addressed by exact request and stream digest. The same cap can be sent again only after a verified local connection failure before dispatch. Later token caps have distinct request bindings. |
| [Task Data schema](https://github.com/NVIDIA-NeMo/Gym/pull/5013#issuecomment-6377342888) | `gym env validate` checks the manifest and metadata-only rows. The driver validates prepared rows against the frozen cohort before model dispatch, including IDs, input shape, and verifier metadata. |

## Stock-client follow-up

| Reviewer concern | Non-Agentic IF evidence |
|---|---|
| [Agent sessions, cleanup, tool grants](https://github.com/NVIDIA-NeMo/Gym/pull/6160#issuecomment-6880439707) | Gym owns session creation and cleanup. The simple_agent runs one step with no tool grants. The Resources Server checks the upstream Chat request before grading. |
| Incomplete delivery and first complete selection | The tests exercise a capped delivery followed by a complete one. The selected answer stays fixed whether its grade passes or fails. |
| Refitting and automatic retries | The driver checks single-attempt settings and rejects sampling and body overrides. Frozen caps and seed are verified against upstream receipts. |
| Token retention and judge projection | An end-to-end synthetic CLI run retained reasoning, token IDs, and log probabilities. The judge received the separate visible projection. |
| Provider repetition | Tests cover `native_finish_reason=repetition` and `stop_reason=repetition_detected`, including a marker on an earlier stream chunk. |
| External-contributor CI gate | Hosted Gym CI requires maintainer authorization of the submitted head. The EFB configuration has its own CI and deployed smoke. |

## Later Agentic IF changes

| Review or change | Non-Agentic IF behavior |
|---|---|
| [Judge outages #6473](https://github.com/NVIDIA-NeMo/Gym/pull/6473) | A task with exhausted, receipted server errors waits for resume while other tasks finish. Denied access and ambiguous dispatch stop admissions. Truncated error bodies retain their HTTP status. A truncated success is ambiguous. Settled results are published before the error is raised, and selected tasks awaiting results count as missing. Resume validates published rows against saved evidence. |
| [Large evidence indexes #6581](https://github.com/NVIDIA-NeMo/Gym/pull/6581) | The frozen rubrics already use visible quotes. No evidence span index is constructed. A rejected request has no binary grade. |
| [Manifest selection #6234](https://github.com/NVIDIA-NeMo/Gym/pull/6234) | The manifest declares text input, instruction following, context preservation, requirements, maintainer and the complete-cohort metric. |
| [Delivery and output permissions #7156](https://github.com/NVIDIA-NeMo/Gym/pull/7156) | Only verified stop, length and eligible inert function calls reach the frozen rubrics. Cancellation and filtering cannot lower accuracy. Verified empty responses use their own rubrics. The driver secures the Slurm artifacts and model calls even when the private parent of the mount is hidden. |
| [Effort, limits and endpoint outages #7279](https://github.com/NVIDIA-NeMo/Gym/pull/7279) | The release owns reasoning settings, seed and context-bounded caps. The driver rejects extra template and sampling settings. Ambiguous policy HTTP failures halt admissions without spending another cap. No hosted-provider or alternate-effort profile is declared. |
| [Cached verification #7504](https://github.com/NVIDIA-NeMo/Gym/pull/7504) | Cached verification checks the selected judge response, transport receipts and attempt sequence before reuse. A judge connection known to have failed before dispatch can resume. An ambiguous disconnect keeps its receipt for reconciliation. |
| [Model-call tracking #6216](https://github.com/NVIDIA-NeMo/Gym/pull/6216) | Each cap has a separate Gym attempt ID. With observability enabled, Gym records the selected policy response ID and joins it to Gym's model-call capture and trajectory. The synthetic CLI run reports one healthy turn and no missing checks. |
