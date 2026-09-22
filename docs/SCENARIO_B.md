# Scenario B — CADT-Augmented Federated Learning

Scenario B reuses Scenario A's exact three agency clients, human training rows, training-fitted preprocessor, shared human-only validation set, and locked human-only final-test reference. Its model/scenario name and artifact root are separate.

The required lineage is: frozen Scenario A federated teacher → CADT probabilities/confidence → configured domain similarity and reliability → configured filtering → configured sample weighting → three-client federated training.

Each retained CADT row is assigned exactly once. It is allocated to the currently least-loaded agency client that has human training examples for its pseudo-label class, with stable record-ID and partition-ID tie breaking. CADT is not replicated and no fourth client is added. This is a neutral implementation policy, not evidence that a CADT project belongs to that rating agency; it should later be included in allocation sensitivity analysis.

Validation is copied unchanged from Scenario A and checked as human-only. Final-test data is not copied or loaded; the Scenario B bundle stores only Scenario A's locked-test reference. Training matrices use configured row weights, while validation matrices do not.
