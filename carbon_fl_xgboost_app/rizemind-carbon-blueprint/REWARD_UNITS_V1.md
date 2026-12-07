# Focused offline reward units

`scripts.reward_units_v1` uses the validated V7 capture verification, exact
Macro-F1/Shapley, adaptive allocation, SQLite, accumulation and completion
interfaces. It omits fairness and counterfactual policy reports. The original
`scripts.reward_analysis_v1` and all scientific implementations remain unchanged.

Configuration schema: `reward_units_orchestration_v1`. It uses the original
analysis configuration fields and adds `units_orchestrator_sha256`, a required
raw-byte pin for this entry point. Existing orchestration and scientific source
pins remain required. There is no training entry point in analysis mode.

The prospective authorization's `reward_policy_reference.path` must use the
resolved-budget contract's project-relative artifact path, for example
`reward_configs/adaptive_v1.json`. Its byte hash remains mandatory. The units
preflight rejects an absolute policy locator before publishing a schedule.
Other external source locators retain their existing validated contracts.

Verification only:

```powershell
.\.venv\Scripts\python.exe -m scripts.reward_units_v1 --config <configuration> --config-sha256 <verified-raw-sha256>
```

Explicitly approved analysis additionally requires the exact `reward_analysis`
permission for that run and configuration hash:

```powershell
.\.venv\Scripts\python.exe -m scripts.reward_units_v1 --config <configuration> --config-sha256 <verified-raw-sha256> --execute-approved-analysis
```

These are syntax examples. Actual source-bound commands are recorded in the
checkpoint process records. The output must be new and isolated. A complete
calculation stage precedes ledger creation. Completion and nonpayable settlement
draft verification are preserved; no draft acceptance or payment is performed.
The execution controller restores the empty workflow permission catalog afterward.
