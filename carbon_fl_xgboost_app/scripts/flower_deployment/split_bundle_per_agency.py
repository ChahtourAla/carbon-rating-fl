"""Copy a Scenario A/B bundle into three isolated client bundle directories."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from carbon_fl_xgboost.deployment_bundle import assert_isolated_client, verified_preprocessor


def split_bundle(source: Path, output: Path, scenario: str) -> None:
    snapshot_name = f"scenario_{scenario.lower()}_config_snapshot.json"
    snapshot = json.loads((source / snapshot_name).read_text(encoding="utf-8"))
    preprocessor = verified_preprocessor(snapshot)
    manifest = pd.read_csv(source / "client_manifest.csv")
    expected = [(0, "calyx"), (1, "bezero"), (2, "sylvera")]
    observed = [(int(row.partition_id), str(row.agency)) for row in manifest.itertuples()]
    if sorted(observed) != expected:
        raise ValueError("Bundle manifest does not match the fixed agency mapping")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.mkdir(parents=True)
    for partition, agency in expected:
        dest = output / f"{partition}_{agency}"
        (dest / "clients").mkdir(parents=True)
        name = f"{partition}_{agency}_train.csv"
        shutil.copy2(source / "clients" / name, dest / "clients" / name)
        for shared in (snapshot_name, "client_manifest.csv", "shared_human_validation.csv", "locked_test_reference.json"):
            shutil.copy2(source / shared, dest / shared)
        shutil.copy2(preprocessor, dest / "preprocessor.joblib")
        verified_preprocessor(snapshot, dest / "preprocessor.joblib")
        assert_isolated_client(dest, partition, agency)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenario", choices=["A", "B"], required=True)
    args = parser.parse_args()
    split_bundle(args.source, args.output, args.scenario)


if __name__ == "__main__":
    main()
