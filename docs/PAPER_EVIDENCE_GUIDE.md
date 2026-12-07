# Paper evidence: verify, package, and share

The paper's empirical contribution is the **joint diagnostic evidence** on agency disagreement, matched training construction, heterogeneous clients, and pseudo-labeled auxiliary influence. The controls do not establish a causal interaction or a new learning algorithm. No additional scientific experiment is required for this documentation update.

## Verify the delivered package

In PowerShell:

```powershell
Set-Location 'C:\Users\AV11150\Desktop\RESEARCH\DATA'
$Python = '.\carbon_fl_xgboost_app\.venv\Scripts\python.exe'
$Paper = 'C:\Users\AV11150\Desktop\Multi_Agency_Federated_Carbon_Credit_Rating_under_Data_Heterogeneity_and_Reliability_Aware_Auxiliary_Data'
& $Python .\carbon_fl_xgboost_app\scripts\verify_paper_evidence.py "$Paper\supplementary\evidence_bundle"
if ($LASTEXITCODE -ne 0) { throw 'Evidence verification failed' }
```

This checks hashes, all diagnostic method/seed pairs, sample means/SDs, and settings coverage. It uses saved summaries only; it does not train, predict, choose a model, or reopen test records. Success prints `status: PASS`. The separately selected baseline tables are packaged but are not included in this diagnostic aggregate contract.

Open the linked index:

```powershell
Invoke-Item "$Paper\supplementary\evidence_bundle\README.md"
```

The archive to attach alongside the manuscript is `supplementary\evidence_bundle.zip`. The directory contains the same files. The package is not automatically uploaded by copying `main.tex` to an online editor. Follow the submission system's supplementary-file rules. No public archive URL or provider redistribution license is asserted.

## Rebuild a new package from the same completed evidence

Use a new output path on each build. Existing output is protected from overwrite.

```powershell
$EvidenceRun = '.\carbon_fl_xgboost_app\artifacts\diagnostics\diag_full_20261009_091117'
$Analysis = "$EvidenceRun\analyses\test\49f577cfd58fabfd\attempts\1791555025876837500"
$Package = ".\paper_update_notes\evidence_$(Get-Date -Format 'yyyyMMdd_HHmmss')"
& $Python .\carbon_fl_xgboost_app\scripts\build_paper_evidence.py `
    --run $EvidenceRun --analysis $Analysis --paper $Paper `
    --output "$Package\bundle" --provenance "$Package\local_provenance.json" `
    --names .\configs\paper_evidence_method_names.json
if ($LASTEXITCODE -ne 0) { throw 'Evidence packaging failed; retain the failed output for inspection and use a new output path after fixing the cause' }
```

The builder checks completion records for every diagnostic model/evaluation and hashes of selected small metadata files, then compares publication per-seed values with the saved analysis. It copies only an explicit list of summary files and extracts the inspected update functions. It does not claim that source excerpts alone are a standalone implementation or that all original model/prediction hashes were checked by this packaging command. Absolute source paths remain in the local provenance file, outside the portable bundle.

The portable verifier runs automatically after packaging. A mismatch or missing source produces a nonzero exit code. Never modify scientific results to make packaging pass. The original completed run remains immutable.

## Development checks

```powershell
& $Python -m pytest .\carbon_fl_xgboost_app\tests\test_paper_evidence.py -q
if ($LASTEXITCODE -ne 0) { throw 'Evidence tests failed' }
```

These are synthetic file fixtures, not scientific training experiments. They exercise missing/modified files, unsafe paths, duplicate/missing seeds, invalid score/split values, incorrect sample SD, and missing model settings.

## Access boundaries

The bundle includes a feature dictionary, missingness, label mapping, per-seed/aggregate scores, agreement matrices, teacher/coverage summaries, model settings, candidate catalogues, update excerpts, and reproduction instructions. It excludes source records, canonical project IDs, predictions, fitted models, credentials, and local provenance.

Summary verification needs only Python. Recomputing per-project scores, agreement, or bootstrap intervals requires authorized underlying artifacts. Full retraining additionally requires provider data, the complete implementation, frozen teacher/preprocessing/selection dependencies, and split/identity artifacts. The existing [diagnostic run guide](DIAGNOSTICS_RUN_GUIDE.md) documents staged reproduction; do not launch it merely to verify summaries. Provider terms and availability determine whether another reader can fully reproduce the experiment. Hashes are integrity checks, not proof of model correctness or data-access permission.
