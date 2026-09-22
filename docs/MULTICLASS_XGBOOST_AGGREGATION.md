# Multiclass XGBoost aggregation validation

`carbon_fl_xgboost.multiclass_fedxgb_bagging` appends complete multiclass boosting iterations. For the configured three-class objective, every iteration must contain the ordered class groups `0, 1, 2`; tree IDs must be unique and contiguous; iteration pointers must start at zero, increase strictly, and end at the declared tree count.

Every client update, including the first, is validated before use. Aggregation rejects malformed JSON, missing tree/class metadata, inconsistent declared tree counts, duplicate IDs, invalid iteration boundaries, incorrect class-group ordering, non-multiclass objectives, non-GBTree boosters, and incompatible objective/class/feature/target metadata. Missing `tree_info` is not reconstructed or defaulted because doing so would invent class ownership.

The executable tests train real XGBoost multiclass models using the installed library, aggregate two local boosting rounds from three clients over multiple federation rounds, verify every tree and pointer, save/reload the result, and require identical predictions after in-memory and disk serialization.
