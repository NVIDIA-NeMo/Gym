# Validation of SaaS Bench v1.1

Qualification must use the final source revision, freshly prepared assets and the
standard `single_agent_turn_legacy` pairing. Historical results from a different
episode path do not qualify this integration.

Run ten distinct official evaluation rows with at most ten browser actions each.
Inspect live verifier scores, masks, failure kinds, policy call identities and
application cleanup. Include zero and partial rewards rather than treating only
solved tasks as valid execution. Repeat the affected grader fixtures against the
original and corrected revisions to disclose scoring changes.

For training, run two optimizer updates on a small frozen task/rubric subset.
Require finite rewards and gradients, actor-only captured output and trajectory,
retriable infrastructure failures, successful weight updates and a verified final
checkpoint. Training recipes and cluster launch instructions belong in NeMo RL.

Record exact source and dependency pins, commands, model identity, task IDs,
result rows and cleanup evidence with each qualification result. Remove private
cluster details before attaching public evidence.

## Corrected-checkpoint comparison

`grader-comparison.json` records controlled before/after checkpoint results. It
is separate from real-model rollouts and full-task scores. The missing form and
workbook checkpoints previously raised recursive exceptions and produced no
grade; they now return an unmasked failed checkpoint. A NULL Captured At date
previously earned the one-point date checkpoint and now earns zero. Wrong dates
and correct dates retain their respective zero and full checkpoint rewards.

To reproduce, download the two `verify.py` files from the pinned upstream URLs
in that report as `healthcare_045.py` and `software_025.py` in a local folder,
then run:

```bash
python benchmarks/saas_bench_v11/compare_graders.py \
  --upstream-dir "$UPSTREAM_GRADERS" --output /tmp/grader-comparison.json
```

The comparison checks the original file hashes before executing the selected
checkpoint functions against identical fixture state. It starts no model or app.
