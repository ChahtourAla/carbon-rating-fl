from pathlib import Path
import pytest
from carbon_fl_xgboost.final_evaluation_v2 import evaluate_frozen_v2


def test_final_evaluation_requires_exact_authorization(tmp_path: Path):
    with pytest.raises(PermissionError, match="authorization"):
        evaluate_frozen_v2(tmp_path, {}, frozen_artifact=tmp_path / "frozen.json",
                           output_directory=tmp_path / "out", authorization_token="no", experiment_id="x")


def test_final_evaluation_refuses_existing_output(tmp_path: Path):
    output = tmp_path / "out"; output.mkdir()
    with pytest.raises(PermissionError):
        evaluate_frozen_v2(tmp_path, {}, frozen_artifact=tmp_path / "frozen.json",
                           output_directory=output, authorization_token="no", experiment_id="x")
