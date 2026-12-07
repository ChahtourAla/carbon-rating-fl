# Flower deployment verification

Status: **in progress**. Do not describe the full deployment study as complete
until all ten requested runs and their parity and final-test checks pass.

The V7 reference run is
`artifacts/experiments_v7/complete_v7_20260925_215345`; its completion record
reports 120 final evaluations. The paper's equal-reliability primary diagnostic
is from `artifacts/diagnostics/diag_full_20261009_091117`, which is a different
training configuration from V7's `final_confidence_reliability_aware` method.
The equal-reliability diagnostic sorts agencies as BeZero, Calyx, Sylvera;
deployment preserves IDs 0=Calyx, 1=BeZero, 2=Sylvera and uses order 1,0,2
for this method. Scenario A uses order 0,1,2.

On Windows with the project virtual environment (Flower 1.25.0 and XGBoost
3.1.3), `flower_deployment_runs/smoke_20261207_a42_07` completed two Scenario A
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

The probability-averaging baseline retrains each agency's previously
validation-selected candidate from the human-only bundle and checks its
validation probabilities against its saved local model. Uniform and
training-size-weighted ensembles have been frozen and evaluated through
`evaluate_frozen_v2.py` for all five seeds. Their output is local under
`flower_deployment_runs/ensemble_20261207_seed<seed>_01/`.

See [the deployment README](../scripts/flower_deployment/README.md) for the
smoke command, output layout, and multi-machine limitations. The local run uses
insecure loopback communication and does not establish independent agency data
custody, secure aggregation, or formal privacy guarantees. Reported protobuf
sizes exclude transport-level overhead. The test set was previously examined;
these results do not create a new untouched holdout.
