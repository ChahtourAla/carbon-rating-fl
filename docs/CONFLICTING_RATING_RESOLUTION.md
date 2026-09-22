# Conflicting rating resolution policies

The versioned configuration is [`configs/conflicting_rating_resolution_v1.json`](../configs/conflicting_rating_resolution_v1.json). It records the historical metadata precedence, Tier 1 override, Calyx/BeZero/Sylvera weights of 0.5/0.3/0.2, and half-to-even rounding. No scientific justification was found for those label-resolution choices, so the historical rule is a baseline and `primary_policy` is deliberately `null`.

Six named policies are supported: keep agency records separate, majority vote with unresolved ties, unweighted average, the existing weighted rule, conservative/worst tier, and exclusion on disagreement. Majority voting counts rating records rather than silently collapsing multiple records from the same agency.

Generate the comparison report:

```powershell
.\carbon_fl_xgboost_app\.venv\Scripts\python.exe .\carbon_fl_xgboost_app\scripts\generate_conflicting_rating_report.py --version conflicting_rating_resolution_v1
```

The report is derived from project-matching-v2 rating rows and compares every policy for every multi-rating group. It does not alter the matched dataset or choose a primary policy.
