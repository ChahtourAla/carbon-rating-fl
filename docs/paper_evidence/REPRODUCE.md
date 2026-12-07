# Verification and reproduction

## 1. Verify summaries without restricted data

Extract the archive, open PowerShell in this directory, and run with Python 3.10 or later:

```powershell
python .\verify_paper_evidence.py .
if ($LASTEXITCODE -ne 0) { throw 'Evidence verification failed' }
```

This uses only Python's standard library. It checks file hashes, complete diagnostic method/seed coverage, the mean and sample standard deviation recomputed from per-seed Macro-F1, and model-setting coverage. It trains no models, reads no prediction records, and makes no new test-set query. `status: PASS` and exit code zero indicate success within this scope. Missing or altered evidence returns a nonzero exit code; obtain a complete original package rather than editing the manifest to hide an error.

Hashes are integrity checks against the supplied manifest, not a digital signature or independent validation of the experiment. Baseline scores, per-project metrics, confidence intervals, and source-label agreement cannot be independently regenerated from summary tables alone.

## 2. Recompute prediction-level analyses with authorized artifacts

Per-project predictions and matched ratings are deliberately not bundled. With permission to access these artifacts, use the existing statistical-analysis implementation and frozen analysis configuration. Preserve the canonical project alignment, class order, per-seed bootstrap seed and repetitions, and the full-evaluation-record resampling for Tier 1 F1. Repeated projects across seeds preclude treating the splits as independent replications. Any new test-prediction analysis must be descriptive and recorded under the existing test-access protocol; it must not select policies or models.

## 3. Reproduce training with authorized data and the full implementation

The [full run guide](FULL_RUN_GUIDE.md) describes environment checks, staged preparation, training, validation analysis, explicitly authorized final evaluation, reporting, status checks, and resume. Its example checkout path must be adjusted for a new checkout. The guide is not an instruction to rerun training merely to verify this package.

Full reproduction requires the complete application, the source datasets under their access terms, the canonical matching/target/split artifacts, and frozen teacher, transformation, preprocessing, and selection dependencies recorded by the original manifests. Inspect the feature dictionary, mappings, training-count and settings files before comparing outputs. Selected baselines and reused teachers have separate validation-selection histories. Do not substitute reconstructed labels, teachers, or splits without reporting the change.

The environment inventory is not a contemporaneous training lockfile, and the summary package is not sufficient for bitwise model reproduction. The original run must remain immutable; use a new run for any retraining. No data-access credentials or rights to redistribute provider records are supplied.
