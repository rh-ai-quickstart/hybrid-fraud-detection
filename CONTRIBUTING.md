# Contributing

Thanks for your interest in improving this quickstart.

## Claims first

Every factual assertion visible in the README or UI is tracked in
`tests/claim_registry.yaml`. If you add or change a claim:

1. Add or update its entry (id, value, file, line, source, verified).
2. Keep `verified: false` until you have measured evidence; set
   `verified: true` and `verified_date` only after reproducing the number.
3. Run `make audit-claims` -- unverified claims are listed, not hidden.

Performance numbers without evidence should not ship as facts.

## Local gates before you push

```bash
make test-contracts     # Stage 0: OpenAPI spec parses and matches the app
make test-unit          # Stage 2: scoring logic (LLM mocked)
make test-publication   # Stage 5: README structure, links, tags, claims
make audit-claims       # list claims still needing evidence
ruff check src/ tests/  # lint
bash -n demo.sh         # launcher syntax
```

CI runs the same checks plus container build, Helm lint, and compose
config validation.

## Design notes for reviewers

- The LLM path is deliberately an **independent** second opinion: the rule
  engine's signals are not included in the model prompt. Feeding the model
  the rule verdicts anchors it on them and removes the value of the hybrid
  design. Please preserve this when refactoring `LLMScorer`.
- The system prompt includes calibration examples so small CPU-friendly
  models can discriminate routine payments from fraud patterns. If you
  change them, verify discrimination with held-out transactions (a routine
  payment and a fraud pattern that are NOT in the examples) -- scoring both
  the same means the calibration is broken.
- Example rules, country lists, and weights are teaching data, not policy.
  Keep them clearly labeled as illustrative.

## Pull requests

- Keep PRs focused; describe what a learner will see change.
- New dependencies must be justified and pinned in `src/requirements.txt`.
- Never commit real credentials; use `.env.example` for placeholders.
