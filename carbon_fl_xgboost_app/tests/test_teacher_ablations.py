import json
from pathlib import Path

import pandas as pd
import pytest

from carbon_fl_xgboost.teacher_ablations import (
    TeacherAblationError, _training_ids, compare_teacher_predictions, create_teacher_package,
    generate_ablation_predictions, load_ablation_config,
)
from test_cadt_federated_teacher import FederatedTeacherTests, cadt_frame


def test_config_defines_separate_teachers_and_no_implicit_ensemble():
    config = load_ablation_config()
    assert set(config["teacher_types"]) == {"centralized_human_only", "agency_local_human_only", "federated_human_only"}
    assert config["ensemble_policy"] == {"implicit_mixing_allowed": False, "named_ensembles": {}}


def test_training_lineage_rejects_validation_and_wrong_local_agency():
    validation = pd.DataFrame({"project_group_id": ["p1"], "split": ["validation"], "agency": ["calyx"]})
    with pytest.raises(TeacherAblationError, match="split=train"):
        _training_ids(validation, "centralized_human_only", None)
    train = pd.DataFrame({"project_group_id": ["p1"], "split": ["train"], "agency": ["bezero"]})
    with pytest.raises(TeacherAblationError, match="isolated"):
        _training_ids(train, "agency_local_human_only", "calyx")


def _prediction(path: Path, teacher_type: str, name: str, labels: list[str], confidence: list[float]):
    pd.DataFrame({"cadt_record_id": ["c1", "c2"], "teacher_type": teacher_type,
        "teacher_name": name, "pseudo_label": labels, "confidence": confidence,
        "prediction_margin": [0.5, 0.2]}).to_csv(path, index=False)


def test_comparison_reports_agreement_without_mixing(tmp_path):
    first, second = tmp_path / "a.csv", tmp_path / "b.csv"
    _prediction(first, "centralized_human_only", "centralized_human_only", ["Tier 1", "Tier 2"], [0.8, 0.6])
    _prediction(second, "agency_local_human_only", "calyx", ["Tier 1", "Tier 3"], [0.7, 0.9])
    paths = compare_teacher_predictions([first, second], tmp_path / "report")
    report = json.loads(paths["json"].read_text())
    assert report["mixed_predictions_created"] is False
    assert report["pairwise_agreement"][0]["agreement_count"] == 1
    assert report["pairwise_agreement"][0]["agreement_rate"] == 0.5
    with pytest.raises(FileExistsError):
        compare_teacher_predictions([first, second], tmp_path / "report")


def test_comparison_rejects_mixed_teacher_file(tmp_path):
    mixed = tmp_path / "mixed.csv"
    pd.DataFrame({"cadt_record_id": ["c1", "c2"], "teacher_type": ["centralized_human_only", "federated_human_only"],
        "teacher_name": ["central", "federated"], "pseudo_label": ["Tier 1", "Tier 2"],
        "confidence": [0.8, 0.8], "prediction_margin": [0.5, 0.5]}).to_csv(mixed, index=False)
    other = tmp_path / "other.csv"
    _prediction(other, "agency_local_human_only", "calyx", ["Tier 1", "Tier 2"], [0.7, 0.7])
    with pytest.raises(TeacherAblationError, match="mixes multiple teachers"):
        compare_teacher_predictions([mixed, other], tmp_path / "report")


def test_federated_package_and_prediction_are_training_only_and_isolated(tmp_path):
    bundle, frozen, preprocessor = FederatedTeacherTests()._artifacts(tmp_path)
    training = pd.concat([pd.read_csv(path) for path in sorted((bundle / "clients").glob("*_train.csv"))], ignore_index=True)
    package = create_teacher_package(teacher_type="federated_human_only", frozen_artifact=frozen,
        preprocessor_path=preprocessor, human_training=training, output_directory=tmp_path / "package",
        seed=42, repo_root=tmp_path)
    package_data = json.loads(package.read_text())
    assert package_data["validation_records_used"] is False
    assert package_data["test_records_used"] is False
    assert package_data["cadt_records_used"] is False
    paths = generate_ablation_predictions(package_path=package, cadt_raw=cadt_frame(["Tier 1"] * 3),
        output_directory=tmp_path / "predictions", repo_root=tmp_path)
    result = pd.read_csv(paths["predictions"])
    assert result["teacher_type"].unique().tolist() == ["federated_human_only"]
    assert result["teacher_name"].unique().tolist() == ["federated_human_only"]
    assert result["pseudo_label"].isin(["Tier 1", "Tier 2", "Tier 3"]).all()
    assert result[["probability_tier_1", "probability_tier_2", "probability_tier_3"]].sum(axis=1).sub(1).abs().max() < 1e-6
