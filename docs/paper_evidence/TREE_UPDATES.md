# Tree-update implementation

The companion `implementation/` files are verbatim function excerpts from the inspected implementation. Their index records the source-file SHA-256 at packaging time. They are inspection aids, not standalone executable modules, a new algorithm, or proof of a distributed/private deployment.

## Bagging

At each cycle, every participating client starts from the **same cycle-start model**. Each adds the configured number of local boosting rounds using its own rows and sample weights. For an existing model, only the newly added rounds are sliced out. At the initial cycle each client fits its initial update independently. Client updates are appended in sorted client order to the previous ensemble. Clients do not see updates from earlier clients within that same cycle.

The aggregator appends all trees and class identifiers, renumbers tree IDs, offsets iteration pointers, and updates the tree count. It validates objective, booster, class count, feature count, target count, and ordered per-class trees before and after concatenation. A multiclass round contains one tree per class in this implementation. This is tree concatenation, not averaging leaf parameters or separately fitted prediction probabilities.

## Cyclic

Each client continues the **complete model returned by the preceding client**. Client keys are sorted, then rotated by `(seed + cycle - 1) % number_of_clients`. The full model is retained after each client's local rounds. Thus bagging and cyclic differ even when their total number of added boosting rounds is the same.

## Budgets, features, and checkpoint selection

Validation Macro-F1 is computed after each cycle. The earliest checkpoint improving by more than `1e-12` is retained. The minimum-cycle setting controls when patience may stop training; it does not prohibit choosing an earlier best checkpoint. The complete per-seed settings file reports executed cycles, selected cycle, selected boosted rounds, local rounds, maximum cycles, minimum cycles, patience, and XGBoost parameters.

Centralized training uses one matrix and its configured boosting rounds per cycle. Removing a client changes the update budget unless separately controlled. The training-count file records client populations and weights. Neither equal candidate counts nor equal cycles alone guarantees equal capacity or compute.

Feature order and meaning must agree across clients. The shared one-hot condition fits its preprocessor on the declared reference training rows. Hashing uses fixed feature blocks; local numerical medians differ by client, while the local-hash evaluation encoder uses fixed zeros. This fallback and representation change prevent a pure one-factor interpretation of preprocessing scope.

The source excerpts and paper describe a single-process simulation. No network transport, client isolation, formal privacy, or communication benchmark is established by these results.
