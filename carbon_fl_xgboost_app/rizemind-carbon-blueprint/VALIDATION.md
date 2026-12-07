# Implementation validation — 2026-10-19

The maintained V7 runner, new Flower clients/strategy and actual Rizemind coalition
aggregation were exercised offline under Flower 1.25.0 and XGBoost 3.1.3.
All five saved V7 models were reproduced byte-for-byte, with exact validation
probabilities and the same selected rounds. No final-test features were evaluated.

| Seed | Selected round | Completed rounds | Saved V7 model hash matches |
|---:|---:|---:|---|
| 42 | 4 | 19 | yes |
| 123 | 60 | 60 | yes |
| 2026 | 60 | 60 | yes |
| 777 | 23 | 38 | yes |
| 1001 | 34 | 49 | yes |

Machine-readable evidence: [validation/equivalence_20261019.json](validation/equivalence_20261019.json).
Full offline artifacts: `artifacts/v7_equivalence_final/`.
The earlier XGBoost 3.3.0 checks were retained separately; they demonstrated why
the historical XGBoost version must be pinned.

Additional checks passed:

- 41 unittest tests, including transaction-intent durability, duplicate submission
  prevention, chain mismatch, uncertain sends, refused replacement, reverted fees,
  large integer fees, missing L1 fees, CADT weights, feature scope, stopping rules,
  coalition training isolation rules, partial-run handling, completed-model tampering,
  overlapping timing intervals and report generation with Decimal fee values.
- Ruff lint and formatting checks.
- Locked dependency consistency (`uv lock --check --offline`).
- Docker Compose configuration parsing for the eight-service three-client deployment,
  using the public Anvil test mnemonic solely as a temporary validation value.
- CLI help and the installed Flower 1.25 server/node/executor argument interfaces.

Transaction behavior tests use mocked upstream RPC responses. Report test fixtures
exist only in temporary test directories; they are not benchmark observations.
Docker Compose parsing is not a successful image build or live deployment.

Not verified in this session: Docker image build, Solidity compilation/tests,
local-chain end-to-end execution, public RPC availability, funded accounts,
RizeNet permission status or any public-testnet transaction. Docker's engine was
unavailable and Foundry was absent from PATH. No public-network fee or latency
results are claimed, and no full comparison was launched.

Partial stateful training runs are not resumed at an intermediate round. The CLI
reconciles their transactions, preserves them as incomplete, and can continue the
remaining batch jobs. A failed seed/network must be retried as a fresh isolated run.
Post-run finalized-tag timings are upper bounds; they are not exact finality latencies.

Use [RUNBOOK.md](RUNBOOK.md) to perform the remaining live checks and experiments.
