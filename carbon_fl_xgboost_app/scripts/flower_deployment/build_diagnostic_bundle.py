"""Materialize a new Scenario B adapter from saved diagnostic memberships and V7 rows.

Historical inputs are read only. The result must be independently checked
against the saved diagnostic validation history and selected model before use.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from carbon_fl_xgboost.feature_schema import select_predictive_features


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(reference: Path, diagnostic: Path, seed: int, output: Path) -> None:
    seed_dir = diagnostic.parent.parent
    status = json.loads((seed_dir / "status.json").read_text(encoding="utf-8"))
    if status.get("status") != "complete" or Path(status["attempt"]).resolve() != diagnostic.resolve():
        raise ValueError("Diagnostic attempt is not the recorded completed attempt")
    recorded = {str(key).replace("\\", "/"): value for key, value in status["outputs"].items()}
    for name in ("frozen.json", "encoder.joblib", "model.json", "history.csv", "validation_predictions.csv",
                 "training_calyx.csv", "training_bezero.csv", "training_sylvera.csv"):
        path = diagnostic / name
        relative = path.relative_to(seed_dir).as_posix()
        if recorded.get(relative) != digest(path):
            raise ValueError(f"Diagnostic completion hash mismatch for {name}")
    frozen = json.loads((diagnostic / "frozen.json").read_text(encoding="utf-8"))
    if frozen.get("seed") != seed or frozen.get("experiment", {}).get("id") != "cadt_equal":
        raise ValueError("Expected the saved equal-reliability diagnostic for this seed")
    encoder = diagnostic / "encoder.joblib"
    if digest(encoder) != frozen["encoder_sha256"]:
        raise ValueError("Saved diagnostic encoder hash mismatch")
    if digest(diagnostic / "model.json") != frozen["model_sha256"]:
        raise ValueError("Saved diagnostic model hash mismatch")
    prep = joblib.load(encoder)
    bundles = reference / "bundles"
    base = bundles / "cadt" / "final_confidence_reliability_aware" / f"seed_{seed}"
    snapshot = json.loads((base / "scenario_b_config_snapshot.json").read_text(encoding="utf-8"))
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    # Verify all inputs before creating any output. Candidates are all existing
    # same-agency V7 bundle rows; duplicate feature rows must encode identically.
    assembled = {}
    manifest_rows = []
    variants = [p / f"seed_{seed}" for p in (bundles / "cadt_ablations").iterdir() if p.is_dir()]
    variants.append(base)
    for partition, agency in enumerate(("calyx", "bezero", "sylvera")):
        membership_path = diagnostic / f"training_{agency}.csv"
        membership = pd.read_csv(membership_path, low_memory=False, dtype={"project_group_id": str})
        if membership.project_group_id.duplicated().any() or set(membership["split"]) != {"train"}:
            raise ValueError(f"Invalid diagnostic membership for {agency}")
        candidates = []
        for variant in variants:
            path = variant / "clients" / f"{partition}_{agency}_train.csv"
            if path.is_file():
                frame = pd.read_csv(path, low_memory=False, dtype={"project_group_id": str})
                candidates.append(frame.loc[frame.project_group_id.isin(set(membership.project_group_id))])
        if not candidates:
            raise ValueError(f"No candidate V7 feature rows for {agency}")
        rows = pd.concat(candidates, ignore_index=True, sort=False)
        groups = rows.groupby("project_group_id", sort=False).indices
        if set(membership.project_group_id) - set(groups):
            raise ValueError(f"Missing diagnostic feature rows for {agency}")
        # Encode duplicates together so equivalent representations (including
        # missing values) are compared at the actual model-input boundary.
        repeated = rows.loc[rows.project_group_id.duplicated(keep=False)].reset_index(drop=True)
        if len(repeated):
            encoded = prep.transform(select_predictive_features(repeated))
            for _, indices in repeated.groupby("project_group_id", sort=False).indices.items():
                first = encoded[indices[0]]
                for index in indices[1:]:
                    other = encoded[index]
                    difference = first - other
                    if sparse.issparse(difference):
                        if difference.nnz and np.any(difference.data != 0):
                            raise ValueError(f"Conflicting encoded feature rows for {agency}")
                    elif not np.array_equal(np.asarray(first), np.asarray(other)):
                        raise ValueError(f"Conflicting encoded feature rows for {agency}")
        unique = rows.drop_duplicates("project_group_id").drop(columns=["y_encoded", "split", "sample_weight"], errors="ignore")
        result = membership.merge(unique, on="project_group_id", how="left", validate="one_to_one", sort=False)
        if len(result) != len(membership):
            raise ValueError("Membership join changed the number of rows")
        assembled[agency] = result
        manifest_rows.append({"partition_id": partition, "agency": agency, "sample_count": len(result)})
    output.mkdir(parents=True, exist_ok=False)
    (output / "clients").mkdir()
    for partition, agency in enumerate(("calyx", "bezero", "sylvera")):
        assembled[agency].to_csv(output / "clients" / f"{partition}_{agency}_train.csv", index=False, lineterminator="\n")
    pd.DataFrame(manifest_rows).to_csv(output / "client_manifest.csv", index=False, lineterminator="\n")
    shutil.copy2(base / "shared_human_validation.csv", output / "shared_human_validation.csv")
    shutil.copy2(base / "locked_test_reference.json", output / "locked_test_reference.json")
    shutil.copy2(encoder, output / "preprocessor.joblib")
    snapshot.update({"preprocessor_path": str((output / "preprocessor.joblib").resolve()),
                     "preprocessor_sha256": frozen["encoder_sha256"],
                     "deployment_adapter": {"diagnostic": "cadt_equal", "seed": seed,
                         "diagnostic_frozen_sha256": digest(diagnostic / "frozen.json"),
                         "note": "Feature rows copied from V7 bundles; labels and weights from saved diagnostic memberships. Requires historical parity verification."}})
    (output / "scenario_b_config_snapshot.json").write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--diagnostic-attempt", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.reference_run, args.diagnostic_attempt, args.seed, args.output)


if __name__ == "__main__":
    main()
