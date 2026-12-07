# Diagnostic suite: implementation and verification checklist

## Audit and scope

The audit found reusable loaders, feature preparation, tree-update/aggregation functions,
teacher scaling, and CADT domain/reliability/filter/weight functions. No applicable
AGENTS.md was found in the workspace or checked ancestor directories. Repository output
conventions are extended with an explicit diagnostic resume protocol.

The saved `complete_v7_20260925_215345/reports/final_test_mean_std.csv` confirms:
centralized XGBoost 0.7036, agency cyclic 0.5542, Calyx local 0.5586,
matched human-only 0.5839, raw CADT 0.5303, final CADT 0.5844 (rounded Macro-F1).
The existing final evaluator saves aggregate metrics, not individual predictions.
Reference prediction export therefore runs frozen-model inference into a separate
diagnostic directory and reconciles its scores with the original metrics.

No reference outputs, datasets, paper files, blockchain code, or credentials were edited.
No full five-seed diagnostic matrix was launched.

## Requirements

| Requirement | Implementation / reused components | Verification and outputs |
|---|---|---|
| A: runner and manifests | `diagnostics/runner.py`, `common.py`; existing Git provenance helper | Source/config/environment hashes, lock, failed attempt preservation, completed-output checks; `manifest.json`, task status, PowerShell transcripts |
| B: predictions | Existing frozen models/preprocessors; standard project/seed/split/target/probability schema | Class order, normalization, duplicates, IDs, frozen reference-score reconciliation |
| C: uncertainty | Paired, deterministic per-seed project bootstrap | Unit checks for false positives, absent classes, identical-model zero differences, seed isolation; per-seed intervals and complete-only mean summaries |
| D: agreement | Pre-consensus `human_rating_records.csv` | Conflict exclusion and duplicate collapse; pairwise/linear weighted kappa, count matrices, complete-case three-agency Fleiss' kappa |
| E: client removal | Existing agency training loader | Three removals under fixed preparation and three included-client refits; all-agency and cyclic controls; row/unique/count/conflict audits and size controls |
| F: matched controls | Existing multiclass aggregation and local boosting updates | Central union preserves agency rows/labels/weights; resolved-label controls allocate each project once to an eligible agency; same maximum three-client/central boosting-step budget |
| G: preprocessing | Existing reference encoder; new common hash representation | Stable per-field columns, raw numeric units, pooled vs local imputation, all-missing fallback, centralized hash controls; feature-layout unit tests |
| H: teacher diagnostics | Existing frozen teacher and scaling policy | Raw/scaled validation scores, confusion matrices, entropy/confidence/margins, CADT tier counts, group retention and rejection summaries |
| I: centralized teacher | Existing frozen centralized XGBoost and validation scaling selector | Independent diagnostic path preserves original Scenario B federated-only guard; student settings fixed, teacher hash and scaling recorded |
| J: auxiliary controls | Existing filtering and explicit sample weighting | Human-only/raw/confidence/equal/configured comparisons; deterministic 25%/50% volume and fixed-global-mass controls; assignment and weight audits |
| K: target sensitivity | Existing matched source records, explicit upper-tier-vs-rest map before consensus | Binary conflict/vote audit and cohort reconciliation; two-class aggregation tests and smoke training; no fabricated six-class mapping |
| L: feature sensitivity | Existing feature construction and schema | Source dictionary, all-feature missingness by source, dates/status/credits/combined removals with fitted encoders |
| M: budgets | Existing baseline catalogue resolver and frozen selections | Exact catalogues, selected settings, diagnostic policies and measured task runtimes; no inferred reference runtime |
| N: reporting | CSV/JSON plus Markdown and matplotlib | Missing/failed seed coverage, stale analysis detection, missing pairings, separated binary/three-tier plots, agreement and paired-CI plots |

The fixed diagnostic policy is per-client human-class-balanced, not a rerun of the
paper's independently tuned agency policies. The policy, intercept, training budget,
and validation-selected cycle are recorded. Original tuned models remain available
through reference export. The student always starts fresh.

## Deliberate scientific boundaries

- All results are exploratory follow-up on an already inspected holdout design.
- Test inference is separated behind an explicit CLI flag. It is not part of smoke.
- Per-seed bootstrap intervals condition on saved predictions. Across-seed SD is
  descriptive; no aggregate independent-split CI or equivalence test is claimed.
- Client refits remove the excluded agency from preprocessing fitting, but retain
  historical pooled canonical metadata, matching, and target construction. A fully
  rebuilt leave-agency-out dataset is a different task, not silently approximated.
- Hash-local shared evaluation uses a fixed-zero fallback rather than the clients'
  different medians. This and hash collisions limit one-factor interpretation.
- Fixed auxiliary mass intentionally overrides the original per-row weight cap;
  `mass_override.json` documents the factor and reason.
- Binary mapping audits newly resolvable projects but holds the original cohort
  fixed; excluded projects lack original split assignments. Six-class Calyx labels,
  a new temporal/external holdout, secure aggregation, DP, and real network deployment
  are not supported by the available evidence and are not claimed implemented.
- The centralized-teacher comparison changes teacher outputs and retention together;
  it does not independently establish CADT label accuracy or prove domain mismatch.
- No additional per-variant hyperparameter search is necessary for the implemented
  fixed-policy comparisons. Optional separately tuned comparisons are not included.

## Verification record

The implementation has passed an initial all-configuration smoke (40 configurations,
one seed, two cycles, reduced CADT, 30 bootstrap repetitions). New tests cover aligned
predictions, uncertainty, task integrity/resume, feature semantics, data isolation,
binary consensus, agreement, dependency selection, missing-seed reporting, synthetic
final evaluation/reference export, and both 2/3-class central/bagging/cyclic training.

Final verification outcomes are recorded in `DIAGNOSTIC_VERIFICATION.json` alongside
this document. That file distinguishes completed smoke/tests from unrun full experiments.

## Files and execution

- `configs/diagnostics_v1.json`: 40 explicit experiment specifications, five full seeds,
  fixed training policy, smoke limits, resampling seed/count, and hash dimensions.
- `carbon_fl_xgboost_app/carbon_fl_xgboost/diagnostics/`: task integrity, modeling,
  preparation, analysis, and orchestration modules.
- `carbon_fl_xgboost_app/scripts/run_diagnostics.py` and `.ps1`: entry points.
- `carbon_fl_xgboost_app/tests/test_diagnostics.py`: targeted tests.
- [DIAGNOSTICS_RUN_GUIDE.md](DIAGNOSTICS_RUN_GUIDE.md): complete command sequence,
  minimum/extended suites, failure handling, and resume instructions.

Generated diagnostics and transcripts are excluded from Git by default. No commit
or push is performed. Share selected reports intentionally after reviewing them.
