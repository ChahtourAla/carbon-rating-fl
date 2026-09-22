# Scenario A federated CADT teacher

`configs/cadt_federated_teacher_v1.json` makes the validation-selected Scenario A global XGBoost model the primary CADT teacher. The older centralized and agency-specific logistic-regression pseudo-labelers remain historical baselines only.

The prediction command requires both the frozen federated model and its Scenario A data bundle. Before predicting, it verifies the model hash, preprocessor hash, Scenario A identity, split seed, and every client training row. Every teacher record must be human-rated and marked `split=train`; validation, test, CADT, pseudo-labeled, missing-ID, and duplicate agency/project records fail immediately.

The current CADT input file contains an older `model_predicted_tier`. This field is renamed to `legacy_model_predicted_tier`, retained for audit, and never enters the feature transformer. New outputs include three class probabilities, confidence, top-two probability margin, selected pseudo-label, stable CADT record ID, teacher and preprocessor hashes, prediction timestamp, split seed, and protocol version.

Record IDs hash canonical non-prediction metadata, so changing a legacy label or reordering the input does not change the ID set. Exact duplicate metadata rows receive deterministic occurrence suffixes and remain separately represented. Probabilities must be finite, lie in `[0,1]`, and sum to one within the configured tolerance before any output directory is created.

The versioned output directory contains predictions, complete teacher training IDs, lineage JSON, and a prediction summary. Lineage records the protocol version, split seed, resolved model configuration, model and preprocessor hashes, frozen artifact hash, and a hash of the complete training-ID registry.

```powershell
python scripts/generate_federated_cadt_predictions.py --scenario-a-bundle <bundle> --frozen-teacher <frozen_configuration.json> --output-dir <new-versioned-output>
```
