<!-- gym-draft-review -->
New PRs start in draft. Request an Autobot review in this PR conversation with `/review <sha>`, where `<sha>` is your full commit SHA. `/review-approve <sha>` also counts. Address the findings while the PR is in draft, then click **Ready for review** to request engineering feedback.

The draft gate checks only that a `/review` command was posted at least once on this PR. Bot approval is not required, and pushing another commit does not reset the gate. Marking a PR ready without a prior review command returns it to draft with an explanation.

To start CI for the current commit, comment `/ci <sha>`. Autobot mirrors the commit and releases the protected `public-ci` environment. Each new commit needs a new `/ci` command. You need write access to request CI; contributors without write access should ask a maintainer. Docs-only changes pass the CI command gate automatically.

```mermaid
flowchart LR
    O[Open PR] --> D[Work in draft]
    D --> B[Post /review sha or /review-approve sha]
    B --> F[Address findings]
    F --> R[Mark ready for engineering review]
    D -. No prior review command: returned to draft .-> D
    D --> C[Post /ci sha]
    C --> G[Autobot releases public-ci for that commit]
    G --> T[Run CI]
```
