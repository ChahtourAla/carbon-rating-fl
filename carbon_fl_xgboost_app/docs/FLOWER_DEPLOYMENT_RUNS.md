# Flower deployment verification

Status: **completed locally** for all five seeds in both scenarios. All ten
deployment runs passed replay parity and reproduced the four saved final-test
metrics. The runs used three separate SuperNode processes on one Windows host;
a deployment across three machines has not been tested.

The V7 reference run is
`artifacts/experiments_v7/complete_v7_20260925_215345`; its completion record
reports 120 final evaluations. The paper's equal-reliability primary diagnostic
is from `artifacts/diagnostics/diag_full_20261009_091117`, which is a different
training configuration from V7's `final_confidence_reliability_aware` method.
The equal-reliability diagnostic sorts agencies as BeZero, Calyx, Sylvera;
deployment preserves IDs 0=Calyx, 1=BeZero, 2=Sylvera and uses order 1,0,2
for this method. Scenario A uses order 0,1,2.

On Windows with the project virtual environment (Flower 1.25.0 and XGBoost
3.1.3, Python 3.10.8, Windows NT 10.0.26300.0),
`flower_deployment_runs/smoke_20261207_a42_07` completed two Scenario A
rounds using three SuperNodes. Its recorded Flower and replay validation scores,
round hashes, selected probabilities, and predicted labels matched exactly;
the two scores also matched the historical V7 history. This is a smoke test,
not evidence that the full five-seed study has passed.

For each of the five seeds, the equal-reliability adapter's local emulation
replay matches the saved diagnostic validation history and selected
probabilities within the configured tolerances. Historical V7/diagnostic
histories did not record per-round hashes; those hashes can only be compared
between the deployment and a new replay that has independently passed the
historical validation checks.

The study was started from the app directory with these PowerShell arguments:

```powershell
$v7 = (Resolve-Path 'artifacts/experiments_v7/complete_v7_20260925_215345').Path
$diagnostic = (Resolve-Path 'artifacts/diagnostics/diag_full_20261009_091117').Path
$runs = (Resolve-Path 'flower_deployment_runs').Path
$prior = (Resolve-Path 'flower_deployment_runs/full_20261207_a42_01').Path
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/flower_deployment/run_study.ps1 `
  -RunId 'flower_study_20261207_01' -V7Root $v7 -DiagnosticRoot $diagnostic `
  -RunsRoot $runs -ReuseA42Final $prior
```

Use a new `RunId` for another study. The prior seed-42 gate evaluation is
reused only when the selected model SHA-256 matches, to avoid a repeated
locked-test access.

The probability-averaging baseline retrains each agency's previously
validation-selected candidate from the human-only bundle and checks its
validation probabilities against its saved local model. Uniform and
training-size-weighted ensembles have been frozen and evaluated through
`evaluate_frozen_v2.py` for all five seeds. Their output is local under
`flower_deployment_runs/ensemble_20261207_seed<seed>_01/`.

The completed ensemble evaluations report the following five-seed mean ± sample
SD; these are final-test results, not validation-selection criteria:

| Probability average | Accuracy | Macro-F1 | Weighted-F1 | Balanced accuracy |
|---|---:|---:|---:|---:|
| Uniform | 0.6929 ± 0.0231 | 0.5068 ± 0.0792 | 0.6484 ± 0.0277 | 0.4802 ± 0.0559 |
| Training-size weighted | 0.7200 ± 0.0143 | 0.4668 ± 0.0120 | 0.6898 ± 0.0112 | 0.4655 ± 0.0084 |

All ten deployments have byte-identical per-round hashes against their fresh
replays, identical validation scores and selected probabilities, and matching
predicted labels. Each replay was independently checked against the historical
validation history and selected-model predictions. All four final-test metrics
match the original saved results for every seed. The local, versioned study
manifest is `flower_deployment_runs/flower_study_20261207_01.manifest.json`;
the complete per-seed and aggregate tables are in
`flower_deployment_runs/flower_summary_20261207_01/`.

| Method | Accuracy | Macro-F1 | Weighted-F1 | Balanced accuracy |
|---|---:|---:|---:|---:|
| Flower A / emulation A | 0.6945 ± 0.0199 | 0.5529 ± 0.0750 | 0.6607 ± 0.0265 | 0.5183 ± 0.0652 |
| Flower B equal / emulation B equal | 0.6549 ± 0.0252 | 0.5766 ± 0.0239 | 0.6618 ± 0.0247 | 0.6417 ± 0.0364 |
| Centralized XGBoost | 0.7733 ± 0.0175 | 0.7036 ± 0.0351 | 0.7683 ± 0.0174 | 0.6766 ± 0.0347 |

Across five seeds, A averaged 60 rounds, 561.5 seconds, and 1,126,220
serialized Flower Message bytes per round; B averaged 41.4 rounds, 393.3
seconds, and 974,616 bytes per round. The table includes all three local
baselines and both ensembles in the generated summary. Timing includes local
deployment orchestration and is specific to this host.

Suggested paper wording: The algorithm is FedXgbBagging with a multiclass
aggregation fix. The full sweep used a single-process emulation; the headline
configurations were rerun with the Flower Deployment Engine using three
separate client processes on one machine, and matched the emulation exactly.

See [the deployment README](../scripts/flower_deployment/README.md) for the
smoke command, output layout, and multi-machine limitations. The local run uses
insecure loopback communication and does not establish independent agency data
custody, secure aggregation, or formal privacy guarantees. Reported protobuf
sizes exclude transport-level overhead. The test set was previously examined;
these results do not create a new untouched holdout.
