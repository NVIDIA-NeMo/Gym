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
