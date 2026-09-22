# Scenario A — Fully Federated Human-Only

Scenario A is defined by `configs/scenario_a_federated_human_only_v1.json` and is isolated from every CADT mode. Its fixed client mapping is `0 → Calyx`, `1 → BeZero`, and `2 → Sylvera`. Each client receives only its agency's harmonized human ratings whose canonical project group belongs to the shared training split.

A project rated by more than one agency may appear once in each relevant agency client, but its single canonical split assignment prevents it from crossing train, validation, or test. Same-agency duplicates are collapsed only when their harmonized tiers agree; conflicts fail for manual review.

The preparation command writes three client training files, one shared human-only validation file, client sample/class counts and proportions, a configuration snapshot, and a locked-test reference. It deliberately does not write or load test samples. It reuses the common preprocessor fitted on the complete human training split and validates the common feature allowlist before writing anything.

```powershell
python scripts/prepare_scenario_a.py --seed 42 --preprocessor <common-seed-42-preprocessor.joblib> --output-dir <new-versioned-scenario-a-directory>
flwr run . --run-config "scenario=fully_federated_human_only scenario-a-artifact-root=<absolute-scenario-a-directory> partition-seed=42"
```

The Flower server forces three participating nodes for this scenario, evaluates on the shared validation set, and writes the complete common evaluation structure to `validation_metrics_history.json`. The validation-selected best-round model and resolved run configuration are frozen automatically. Final-test loading remains governed by the separate frozen-configuration final-evaluation command.
