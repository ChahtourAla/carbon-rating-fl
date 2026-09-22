# Protocol Stability Report

**Status: STABLE**

Generated: `2026-09-20T17:34:26.731813+00:00`

## Stability gates

| Gate | Result |
|---|---|
| Required Scientific Decisions Approved | PASS |
| All Manifests Verify | PASS |
| All Five Splits Pass Integrity | PASS |
| All Leakage Checks Pass | PASS |
| Preprocessing Isolation Passes | PASS |
| Validation Smoke Passes Without Final Test | PASS |
| Scientifically Critical Tests Pass | PASS |

## Approved protocol inputs

- Dataset: `human_only_project_dataset_v2` (`18983d3ba70115eddc7b3fea7a1c8a6324042f04ea22db5e638d4bb3d156bad0`)
- Label mapping: `label_harmonization_v1`
- Project matching: `project_matching_v2`
- Conflict policy: `majority_vote`
- Feature schema: `feature_schema_v1`
- Preprocessing: `preprocessing_v2`
- Splits: `project_group_splits_v2`
- Protocol: `federated_carbon_rating_protocol_v2` (declared `stable`)
- Seeds: `42, 123, 2026, 777, 1001`
- Client count: `3`

## Per-seed hashes

| Seed | Preprocessor | Split | Agency hash manifest |
|---:|---|---|---|
| 42 | `811a67b5e5efac44ee3c0fd415116d1298152277ce2a71e139cba92bfcf837ad` | `501a9ffdfbf8af748607fd0ca5cb01e73408282470d8f063ce4b95c3663aa98e` | `f7b15a2182b9fa808fd2c681e36dc6aa5507d70a12f78f430d454858f0374e84` |
| 123 | `1c1a34133fdd14e305ffc1801e0ad0e1df8e7e865bde8c1956063d200a927aaa` | `89f477508fbe2cabfabe2fbdba944c77fa2e804104d23d76dcc7c884b1e4bbc8` | `023347a51f6f4ad9923514bcfc9b96b9d9b50e1661acb2faf674f21da6f3970c` |
| 2026 | `fffb10b97bb45a27ed56b52a2c094390d65041bf106343c1ed51e9e0f229a46a` | `d3f2d18bae10d51ad080163c97a7a01b0edfb7bafc47ed766b2be6c39378063b` | `c8e588dfd0e2d1abf7f9b7e6e6cd73ccf7a849a28a25e747feeef121a8a78fd9` |
| 777 | `e72f70e055fb8dbfc86ee40d081a445db5d97a06854b31db8ebf4f5cbbc2a97f` | `7ce10972217159aba4d4ed407919efc3749583385ae9db8b4faaee2015fb6ac1` | `f4b6897fd44a4af1dedd90d0dfc77cba0a20caa7af9cec946653017e3270a3dc` |
| 1001 | `41f62e7e700ac7648ca394ae69c94a9232aae6c29395d201293a167a13d40e78` | `f086954b9f6934dfd7e984426bdeef45dfacc2869305fad94f1c6bef67c54558` | `6388d544af4b3eeb617e4f821235162c4d25351ece8a3dd90cdd2ac0df4962d9` |

## Verification

- Scientific tests: 327 passed plus 33 subtests, 0 failed, 0 errors, 0 skipped.
- Validation-only smoke test: `pass`; final test loaded: `False`.
- Approved manifest: `PASS`.
- Raw-input manifest: `PASS`.

## Unresolved risks

- **non_scientific_environment** — The separate RizeMind blueprint tests cannot be collected in the Python 3.10 research environment. Run the blueprint suite under Python >=3.12 with rizemind, eth-account, and python-dotenv installed.
- **documented_dataset_limitation** — 260 conflicting-rating projects are excluded from model-ready data under the approved policy. Retain the exclusion count in reporting and include planned conflict-policy sensitivity analyses.
