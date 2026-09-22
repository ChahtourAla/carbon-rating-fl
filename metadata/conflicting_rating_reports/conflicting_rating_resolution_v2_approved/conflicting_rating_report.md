# Conflicting rating policy comparison

Primary project-level policy: `majority_vote`.

Tied majority votes remain unresolved, are retained in audit data, and are excluded from project-level model-ready data. Local agency and real agency-federated experiments retain agency-specific labels.

## Data summary

| Multi-rating groups | Agreement groups | Disagreement groups |
|---:|---:|---:|
| 1134 | 748 | 386 |

> Scope warning: multi-rating groups are groups with multiple rating rows; this includes same-agency duplicate rows. The decision audit identified 700 true multi-agency groups, of which 382 disagree.

## Policy outcomes

| Policy | Resolved | Unresolved/excluded | Tier 1 | Tier 2 | Tier 3 |
|---|---:|---:|---:|---:|---:|
| conservative_worst_tier | 1134 | 0 | 15 | 515 | 604 |
| existing_weighted_rule | 1134 | 0 | 99 | 590 | 445 |
| keep_agency_records_separate | 0 | 1134 | 0 | 0 | 0 |
| majority_vote | 943 | 191 | 24 | 566 | 353 |
| mark_disagreement_and_exclude | 748 | 386 | 15 | 463 | 270 |
| unweighted_average | 1134 | 0 | 22 | 764 | 348 |

## Decision record

- Approval date: `2026-09-20`
- Affected dataset: `human_only_project_dataset_v1`
- Rationale: Majority vote is transparent, avoids unsupported agency weights, avoids treating ordinal tiers as interval-scaled values, and preserves more projects than excluding every disagreement. It is limited to experiment families requiring one project-level target; local and real agency-federated experiments retain agency-specific ratings.
- Known limitation: The current implementation votes per rating record. Same-agency duplicates must be resolved or collapsed before producing the next model-ready project dataset so that duplicate rows cannot create extra votes.

The complete project-level outcomes are stored in the accompanying CSV and JSON files.
