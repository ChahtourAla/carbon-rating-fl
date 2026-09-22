# Experimental protocol v1

The machine-readable protocol is [`configs/experimental_protocol_v1.json`](../configs/experimental_protocol_v1.json). It is the pre-model-revision contract for all later dataset, feature, baseline, federated, CADT, and evaluation work.

The protocol fixes the dataset manifest, three human sources, auxiliary CADT source, current duplicate-resolution behavior, label and feature configuration references, preprocessing boundaries, a shared 64/16/20 human-only split, five experiment seeds, metrics, controlled three-client partitions, tuning restrictions, final-test access, and versioned outputs.

The split itself is not generated in this step. When implemented, one stratified split made with split seed 42 must be frozen and reused across every model, partition, and experiment seed. The five experiment seeds control model, partition, sampling, and tuning randomness; they do not redefine validation or test membership.

Some entries are intentionally marked `pending_*`. The dedicated label, feature, split, and federated-teacher steps must replace those references with validated implementations without silently changing this protocol. In particular, the current duplicate weights and mapping code are recorded, not endorsed as newly selected rules.

Validate the protocol from the repository root without running models:

```powershell
.\carbon_fl_xgboost_app\.venv\Scripts\python.exe .\carbon_fl_xgboost_app\scripts\validate_experimental_protocol.py
```

The command exits nonzero for missing sections, a wrong seed set, unsafe validation/test/CADT use, incomplete metrics, inconsistent client counts or Dirichlet levels, a missing/mismatched dataset manifest, or overwrite-permitting outputs.

The final human-only test set is unavailable for development, tuning, teacher training, preprocessing fitting, or method selection. After all choices are frozen, each seed's final model may be evaluated once for statistical reporting. Test results must not cause configuration changes, and every access must be logged.
