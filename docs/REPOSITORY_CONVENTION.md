# Repository and experiment-output convention

This document defines which files are authoritative and how new experiment
outputs must be stored. It does not change any scientific method.

## Authoritative locations

- `Full_process/`: active offline preparation, consolidation, preprocessing,
  and centralized experiment source code. This directory currently also
  contains legacy generated tables, so a file is not authoritative merely
  because it is present there.
- `carbon_fl_xgboost_app/carbon_fl_xgboost/`: active Flower/XGBoost package.
- `carbon_fl_xgboost_app/scripts/`: active command-line experiment tooling.
- `SCRAPING/`: collection scripts and source-data snapshots.
- `carbon_fl_xgboost_app/data/`: generated FL-ready datasets and fitted
  preprocessing artifacts. These are processed artifacts, not raw sources.

The machine-readable form of this convention is `repository_layout.json`.

## Generated and historical material

- `carbon_fl_xgboost_app/artifacts/` contains legacy results. Some historical
  run folders contain copied source files; those copies are snapshots and must
  not be edited as the active implementation.
- `carbon_fl_xgboost_app/final_model.json` and the files directly under
  `carbon_fl_xgboost_app/artifacts/` are legacy shared-output locations. New
  direct runs no longer write there.
- `carbon_fl_xgboost_app/rizemind-carbon-blueprint/` is a separate deployment
  and blockchain integration project. It is outside the scientific pipeline
  unless a task explicitly names it.

Existing outputs are retained as historical evidence. They must not be
renamed, deleted, or silently regenerated in place.

## New run directories

Every new direct run is written below:

```text
carbon_fl_xgboost_app/artifacts/runs/
  YYYYMMDDTHHMMSSZ__experiment-id__git-short-sha__unique-suffix/
```

Names use UTC, a filesystem-safe experiment identifier, the current Git short
SHA when available, and a random suffix. A `provenance.json` file records the
full commit, dirty-worktree state, creation time, experiment identifier, and
run directory.

The output helper refuses to reuse a non-empty run directory or overwrite a
result file. Trial-plan output roots must also be new or empty. Resuming and
restarting experiments will require an explicit protocol in a later step;
silently reusing directories is not permitted.

The environment variable `CARBON_FL_RUN_DIR` passes an already reserved run
directory to the Flower server. The regular CLI reserves this directory
automatically. A trial-plan run assigns one protected directory per trial.

## Git and working-tree policy

The diagnostic follow-up runner has an explicit staged resume protocol and a
dedicated root: `carbon_fl_xgboost_app/artifacts/diagnostics/diag_<run>/`.
Its immutable manifest records source/configuration hashes, package versions,
and Git provenance. Completed tasks are reused only after hash verification;
failed attempts remain in separate attempt directories. This scoped protocol
does not relax overwrite protection for the original experiment runners.

Every run records the current commit when Git is available. A dirty worktree is
recorded, not cleaned automatically. Existing user modifications always remain
the user's work. Experiment provenance must therefore be interpreted together
with the recorded `git_dirty` value.

## Scope warning

This convention protects new run outputs. It does not yet version raw datasets,
processed datasets, or preprocessing artifacts. Dataset hashing and immutable
data manifests belong to the next implementation phase.
