# Predictive-feature leakage detector

[`configs/forbidden_features_v1.json`](../configs/forbidden_features_v1.json) defines the forbidden categories and aliases. The detector checks configured features, raw predictive inputs, fitted preprocessor inputs, and final encoded names. Names are normalized for case, punctuation, camelCase, sklearn transformer prefixes, and one-hot suffixes.

The active pipeline fails before fitting or transformation if a forbidden field is present. Agency/rating counts and `final_source_agencies`, formerly used by legacy models, are now audit-only and dropped before preprocessing. Historical feature artifacts are preserved and should not be treated as leakage-free revised inputs.
