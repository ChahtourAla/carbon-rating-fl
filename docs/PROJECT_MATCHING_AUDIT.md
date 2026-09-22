# Project matching audit v1

The audit configuration is [`configs/project_matching_audit_v1.json`](../configs/project_matching_audit_v1.json). The audit reproduces the current exact-key, canonical-key, name-country fallback, and transitive union-find behavior without changing it.

Generate a new report from the repository root:

```powershell
.\carbon_fl_xgboost_app\.venv\Scripts\python.exe .\carbon_fl_xgboost_app\scripts\generate_project_matching_audit.py --version project_matching_audit_v1
```

The command writes deterministic JSON and Markdown reports plus CSV files for pair-level evidence, final groups, review issues, and missing identifiers. It refuses to overwrite an existing report directory.

Review flags are heuristics, not verified errors. A possible false match is flagged when a selected name-country edge conflicts on nonblank canonical IDs, a component contains multiple IDs in one registry family, or a component contains indirectly connected pairs without direct matching evidence. Multi-agency name-country buckets larger than three are reported as ambiguous skipped candidates.

## Recommended safer policy—not implemented

- Make versioned registry-family aliases and canonical registry/project IDs the primary automatic evidence.
- Treat name-country equality as a candidate requiring corroborating metadata or manual adjudication.
- Prevent weak fallback edges from creating unchecked transitive merges.
- Review multiple IDs in the same registry family and multiple records from one agency before consolidation.
- Persist pair-level match evidence, confidence, and adjudication status.

Changing matching behavior requires a later protocol version and regenerated split artifacts. This audit does not make that change.
