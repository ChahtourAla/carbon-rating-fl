import json
from pathlib import Path

import pandas as pd
import pytest

from carbon_fl_xgboost.cadt_federated_teacher import generate_cadt_predictions
from carbon_fl_xgboost.scenario_b import (
    MODEL_NAME, SCENARIO_NAME, ScenarioBError, build_scenario_b_frames,
    load_scenario_b_config, load_scenario_b_data, write_scenario_b_bundle,
)
from test_cadt_federated_teacher import FederatedTeacherTests, cadt_frame


def artifacts(root: Path):
    bundle, frozen, preprocessor = FederatedTeacherTests()._artifacts(root)
    generated = generate_cadt_predictions(cadt_raw=cadt_frame(["Tier 1"] * 3), scenario_bundle=bundle,
        frozen_teacher_artifact=frozen, output_directory=root / "teacher_predictions", repo_root=root)
    predictions = pd.read_csv(generated["predictions"])
    return bundle, frozen, preprocessor, generated["lineage"], predictions


def test_config_is_separate_and_preserves_three_clients():
    config = load_scenario_b_config()
    assert config["scenario"] == SCENARIO_NAME
    assert config["model_name"] == MODEL_NAME
    assert [item["agency"] for item in config["clients"]] == ["calyx", "bezero", "sylvera"]
    assert config["evaluation_policy"]["cadt_in_validation_or_test"] is False


def test_build_write_and_load_scenario_b_without_test_data(tmp_path):
    bundle, frozen, preprocessor, lineage, predictions = artifacts(tmp_path)
    clients, validation, manifest, audit = build_scenario_b_frames(scenario_a_bundle=bundle,
        cadt_predictions=predictions, teacher_lineage_path=lineage, frozen_teacher_artifact=frozen,
        repo_root=tmp_path)
    assert sum(frame["has_cadt_predicted"].sum() for frame in clients.values()) == len(predictions)
    assigned_ids = pd.concat([frame.loc[frame["has_cadt_predicted"].eq(1), "cadt_record_id"] for frame in clients.values()])
    assert assigned_ids.is_unique and set(assigned_ids) == set(predictions["cadt_record_id"])
    for partition, frame in clients.items():
        assert (frame["sample_weight"] > 0).all()
        assert frame["sample_weight"].notna().all()
        assert frame.loc[frame["has_cadt_predicted"].eq(1), "weight_reliability"].between(0, 1).all()
    assert validation["has_cadt_predicted"].eq(0).all()
    output = tmp_path / "scenario_b_bundle"
    paths = write_scenario_b_bundle(clients=clients, validation=validation, manifest=manifest,
        build_audit=audit, scenario_a_bundle=bundle, preprocessor_path=preprocessor, output_directory=output)
    assert not (output / "shared_human_test.csv").exists()
    assert json.loads(paths["locked_test_reference"].read_text())["loaded_into_scenario_b_bundle"] is False
    dtrain, dvalidation, train_count, validation_count = load_scenario_b_data(output, 0)
    assert train_count == len(clients[0]) and validation_count == len(validation)
    assert len(dtrain.get_weight()) == train_count
    assert len(dvalidation.get_weight()) == 0
    with pytest.raises(FileExistsError):
        write_scenario_b_bundle(clients=clients, validation=validation, manifest=manifest,
            build_audit=audit, scenario_a_bundle=bundle, preprocessor_path=preprocessor, output_directory=output)


def test_teacher_lineage_mismatch_fails(tmp_path):
    bundle, frozen, _, lineage, predictions = artifacts(tmp_path)
    payload = json.loads(lineage.read_text()); payload["model_sha256"] = "0" * 64; lineage.write_text(json.dumps(payload))
    with pytest.raises(ScenarioBError, match="does not match"):
        build_scenario_b_frames(scenario_a_bundle=bundle, cadt_predictions=predictions,
            teacher_lineage_path=lineage, frozen_teacher_artifact=frozen, repo_root=tmp_path)


def test_runtime_routes_are_separate_and_do_not_reference_test_loader():
    package = Path(__file__).resolve().parents[1] / "carbon_fl_xgboost"
    client_source = (package / "client_app.py").read_text()
    server_source = (package / "server_app.py").read_text()
    scenario_source = (package / "scenario_b.py").read_text()
    assert "scenario-b-artifact-root" in client_source and "scenario-b-artifact-root" in server_source
    assert "load_scenario_b_data" in client_source and "load_scenario_b_validation" in server_source
    assert "load_global_test" not in scenario_source and "shared_human_test.csv" not in scenario_source
