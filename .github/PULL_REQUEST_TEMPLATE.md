<!-- Thanks for contributing to NeMo Gym! Please fill out the sections below. -->

## What does this PR do?

<!-- Briefly describe the change and the motivation. Link any related issue, e.g. "Closes #123". -->

## Validation

<!-- List the exact commands and checks run against the final diff. -->

## Rollouts

<!-- Include representative rollout evidence for behavior-changing environment or agent code, or a justified N/A. -->

## Compatibility and benchmark impact

<!-- Describe compatibility, migration, configuration, or benchmark-result effects, or state "None". -->

## Checklist

<!-- Non-docs CI requires someone with repository write access to comment `/ci <full 40-character head SHA>` for each head. If Autobot cannot vet a fork head, obtain `/ok to test <full 40-character head SHA>` from a qualified NVIDIA-NeMo vetter, then retry `/ci`. -->

- [ ] I have read the [contributing guidelines](https://github.com/NVIDIA-NeMo/Gym/blob/main/CONTRIBUTING.md).
- [ ] The change is focused; unrelated "drive-by" edits are tracked as separate issues/PRs.
- [ ] Tests added or updated and pass locally, or N/A for docs-only / non-code changes (so CI unit/server checks pass when applicable).
- [ ] Documentation added or updated, or N/A with justification.
- [ ] Pre-commit checks pass locally (`pre-commit run --all-files`) (so CI lint/format checks pass).
- [ ] New source files include the required Apache-2.0 SPDX header.
- [ ] All commits have DCO sign-off (`git commit -s`) (so the DCO check passes).
