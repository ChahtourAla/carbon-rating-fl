# Agency-local XGBoost baselines

`configs/local_xgboost_baselines_v1.json` defines Calyx, BeZero, and Sylvera local baselines. A shared canonical project-group registry assigns every project to train, validation, or test before an agency dataset is built. A multi-rated training project is included once in each local agency dataset for which that agency supplied a human rating; it cannot cross splits.

Training uses the agency's own harmonized tier and canonical project metadata. Repeated records from one agency are collapsed only when their tier agrees. A within-agency disagreement fails and requires review. The current human-rating data contain 24 such agency/project conflicts, so scientific runs remain blocked until they are resolved by an approved policy.

All three models reuse the common human-training-fitted preprocessor and the XGBoost search space from `configs/centralized_model_selection_v1.json`. Candidate selection uses the same shared human-only validation projects and Macro-F1. The selection API has no test dataframe or test split option. The shared final human test set may be loaded only by the later authorized final-evaluation stage after a frozen configuration exists.

Each tuning directory stores every trial, the selected and frozen configurations, and machine-readable JSON/CSV agency training size and Tier 1/2/3 distribution. Output directories are create-only and cannot overwrite earlier runs.

After the approved shared split registry and common preprocessor exist, run one model with:

```powershell
python scripts/run_local_xgboost_selection.py --agency calyx --seed 42 --preprocessor <seed-42-preprocessor.joblib> --output-dir <new-versioned-output-directory>
```

Repeat with `bezero` and `sylvera` and each configured seed. The command intentionally has no test-data argument.
