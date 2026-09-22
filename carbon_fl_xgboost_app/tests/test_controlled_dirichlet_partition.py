import json
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from carbon_fl_xgboost.controlled_dirichlet_partition import (ControlledDirichletPartitionError,
    build_controlled_dirichlet_partitions, load_controlled_dirichlet_config,
    write_controlled_dirichlet_partitions, write_failed_allocation_attempts)
from carbon_fl_xgboost.controlled_iid_partition import build_controlled_iid_partitions


def pool(per_tier=300):
    return pd.DataFrame([{"project_group_id": f"project-{label}-{index:04d}", "y_encoded": label,
        "split": "train", "has_human_rating": 1, "has_cadt_predicted": 0,
        "label_source_type": "human", "feature": index}
        for label in range(3) for index in range(per_tier)])


def context():
    return {"validation_ids_sha256": "a" * 64, "locked_test_ids_sha256": "b" * 64,
        "model_family": "xgboost", "feature_pipeline_sha256": "c" * 64,
        "training_policy_sha256": "d" * 64}


def test_config_has_exact_alphas_three_clients_and_minimum_size():
    config = load_controlled_dirichlet_config()
    assert config["supported_alphas"] == [1.0, 0.5, 0.1]
    assert config["client_count"] == 3 and config["minimum_client_size"] == 10


@pytest.mark.parametrize("alpha", [1.0, 0.5, 0.1])
def test_determinism_coverage_exclusivity_and_same_source_as_iid(alpha):
    source = pool(); first = build_controlled_dirichlet_partitions(source, seed=42, alpha=alpha, control_context=context())
    second = build_controlled_dirichlet_partitions(source.sample(frac=1, random_state=99), seed=42, alpha=alpha, control_context=context())
    clients, registry, summary_frame, attempts, summary = first
    assert_frame_equal(registry, second[1]); assert_frame_equal(attempts, second[3])
    combined = pd.concat(clients.values(), ignore_index=True)
    assert len(combined) == len(source) == registry["project_group_id"].nunique()
    assert set(combined["project_group_id"]) == set(source["project_group_id"])
    assert summary["dropped_record_count"] == 0 and summary["duplicated_record_count"] == 0
    assert summary_frame["sample_count"].min() >= 10
    assert attempts["attempt"].nunique() == summary["allocation_attempt_count"]
    assert summary["source_pool_sha256"] == build_controlled_iid_partitions(source, seed=42)[2]["source_pool_sha256"]
    assert len(summary["control_context_sha256"]) == 64


def test_average_heterogeneity_increases_as_alpha_decreases_for_fixed_seed_family():
    source = pool(500); seeds = [42, 123, 2026, 777, 1001]
    averages = {alpha: sum(build_controlled_dirichlet_partitions(source, seed=seed, alpha=alpha, control_context=context())[4]["heterogeneity_score"]
        for seed in seeds) / len(seeds) for alpha in (1.0, 0.5, 0.1)}
    assert averages[0.1] > averages[0.5] > averages[1.0]


def test_unsupported_alpha_and_contaminated_pool_fail():
    with pytest.raises(ControlledDirichletPartitionError, match="Unsupported alpha"):
        build_controlled_dirichlet_partitions(pool(), seed=42, alpha=.2, control_context=context())
    contaminated = pool(); contaminated.loc[0, "has_cadt_predicted"] = 1
    with pytest.raises(ValueError, match="CADT"):
        build_controlled_dirichlet_partitions(contaminated, seed=42, alpha=.5, control_context=context())


def test_attempts_outputs_and_overwrite_protection(tmp_path):
    clients, registry, summary_frame, attempts, summary = build_controlled_dirichlet_partitions(pool(), seed=123, alpha=.1, control_context=context())
    output = tmp_path / "dirichlet"
    paths = write_controlled_dirichlet_partitions(clients=clients, assignment_registry=registry,
        client_summary=summary_frame, attempts=attempts, summary=summary, output_directory=output)
    assert set(paths) == {"client_0", "client_1", "client_2", "assignments", "attempts", "client_summary", "summary", "config"}
    assert json.loads(paths["summary"].read_text())["alpha"] == .1
    assert pd.read_csv(paths["attempts"])["attempt"].nunique() >= 1
    with pytest.raises(FileExistsError):
        write_controlled_dirichlet_partitions(clients=clients, assignment_registry=registry,
            client_summary=summary_frame, attempts=attempts, summary=summary, output_directory=output)


def test_failure_attempts_are_preserved(tmp_path):
    config = load_controlled_dirichlet_config(); config["minimum_client_size"] = 100; config["maximum_allocation_attempts"] = 2
    with pytest.raises(ControlledDirichletPartitionError) as captured:
        build_controlled_dirichlet_partitions(pool(100), seed=42, alpha=.1, control_context=context(), config=config)
    assert captured.value.attempts["attempt"].nunique() == 2
    paths = write_failed_allocation_attempts(captured.value, tmp_path / "failed", seed=42, alpha=.1, config=config)
    failure = json.loads(paths["failure"].read_text())
    assert failure["status"] == "failed" and failure["attempt_count"] == 2


def test_control_context_is_required_and_validated():
    with pytest.raises(ControlledDirichletPartitionError, match="control_context"):
        build_controlled_dirichlet_partitions(pool(), seed=42, alpha=1.0, control_context=None)
    invalid = {**context(), "validation_ids_sha256": "not-a-hash"}
    with pytest.raises(ControlledDirichletPartitionError, match="SHA-256"):
        build_controlled_dirichlet_partitions(pool(), seed=42, alpha=1.0, control_context=invalid)
