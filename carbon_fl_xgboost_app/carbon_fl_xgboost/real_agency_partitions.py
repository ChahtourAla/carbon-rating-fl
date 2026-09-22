"""Real agency-local human partitions, separate from artificial IID/Dirichlet partitions."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any
import pandas as pd

from .feature_schema import REPO_ROOT
from .local_baselines import ALLOWED_AGENCIES, LocalBaselineError, build_agency_training_frame

DEFAULT_CONFIG = REPO_ROOT / "configs" / "real_agency_partitions_v1.json"


class RealAgencyPartitionError(ValueError):
    pass


def load_real_agency_partition_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "1.0" or not str(config.get("policy_id", "")).startswith("real_agency_human_only_partitions_v"):
        raise RealAgencyPartitionError("Unsupported real-agency partition configuration")
    expected = [(0, "calyx"), (1, "bezero"), (2, "sylvera")]
    if [(row.get("client_id"), row.get("agency")) for row in config.get("clients", [])] != expected:
        raise RealAgencyPartitionError("Real agency clients must be Calyx, BeZero, and Sylvera")
    if config.get("partition_family") != "real_agency" or config.get("client_count") != 3:
        raise RealAgencyPartitionError("Real agency partitions must remain separate and use three clients")
    if config.get("human_only") is not True or config.get("cadt_allowed") is not False or config.get("pseudo_labels_allowed") is not False:
        raise RealAgencyPartitionError("Real agency partitions must be human-only")
    if config.get("outputs", {}).get("overwrite_allowed") is not False:
        raise RealAgencyPartitionError("Real agency outputs must prohibit overwrites")
    return config


def _seed_registry(split_registry: pd.DataFrame, seed: int) -> pd.DataFrame:
    required = {"split_seed", "project_group_id", "split"}
    if missing := required - set(split_registry): raise RealAgencyPartitionError(f"Split registry lacks: {sorted(missing)}")
    registry = split_registry.loc[pd.to_numeric(split_registry["split_seed"], errors="raise").eq(seed)].copy()
    if registry.empty: raise RealAgencyPartitionError(f"No global project-group split exists for seed {seed}")
    if registry["project_group_id"].isna().any() or registry["project_group_id"].astype(str).duplicated().any():
        raise RealAgencyPartitionError("Each project group must have exactly one global split assignment per seed")
    if not set(registry["split"]).issubset({"train", "validation", "test"}):
        raise RealAgencyPartitionError("Global registry contains invalid split names")
    return registry


def _assert_human_rating_sources(ratings: pd.DataFrame) -> None:
    if "agency" not in ratings: raise RealAgencyPartitionError("Rating records require agency")
    agencies = set(ratings["agency"].fillna("").astype(str).str.strip().str.lower())
    if not agencies.issubset(set(ALLOWED_AGENCIES)) or "" in agencies:
        raise RealAgencyPartitionError(f"Unexpected agency sources: {sorted(agencies)}")
    for column in ("agency", "source_agency", "source_group", "label_source_type", "source_file"):
        if column in ratings and ratings[column].fillna("").astype(str).str.lower().str.contains("cadt|pseudo", regex=True).any():
            raise RealAgencyPartitionError(f"Human agency ratings contain CADT/pseudo provenance in {column}")
    if "has_cadt_predicted" in ratings and not pd.to_numeric(ratings["has_cadt_predicted"], errors="coerce").fillna(0).eq(0).all():
        raise RealAgencyPartitionError("Human agency ratings contain CADT rows")


def _hash_ids(values: pd.Series) -> str:
    text = "\n".join(sorted(values.dropna().astype(str).unique())) + "\n"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_real_agency_partitions(rating_records: pd.DataFrame, human_projects: pd.DataFrame,
                                 split_registry: pd.DataFrame, *, seed: int,
                                 config: dict[str, Any] | None = None):
    policy = config or load_real_agency_partition_config(); _assert_human_rating_sources(rating_records)
    registry = _seed_registry(split_registry, seed)
    if "match_group_id" not in rating_records: raise RealAgencyPartitionError("Rating records require match_group_id")
    known = set(registry["project_group_id"].astype(str)); rated = set(rating_records["match_group_id"].dropna().astype(str))
    project_groups = set(human_projects["project_group_id"].dropna().astype(str))
    if missing := project_groups - known:
        raise RealAgencyPartitionError(f"Model-ready project groups are missing from the global split: {sorted(missing)[:10]}")
    out_of_scope = rated - known
    if unexpected := out_of_scope & project_groups:
        raise RealAgencyPartitionError(f"Rated model-ready project groups are missing from the global split: {sorted(unexpected)[:10]}")
    if out_of_scope and policy.get("exclude_rating_groups_absent_from_model_ready_registry") is not True:
        raise RealAgencyPartitionError(f"Rated project groups are missing from the global split: {sorted(out_of_scope)[:10]}")
    eligible_ratings = rating_records.loc[rating_records["match_group_id"].astype(str).isin(known)].copy()
    clients = {}; summaries = []; observation_rows = []
    for item in policy["clients"]:
        client_id, agency = int(item["client_id"]), item["agency"]
        try:
            frame, source_summary = build_agency_training_frame(
                eligible_ratings, human_projects, split_registry, agency=agency, seed=seed)
        except LocalBaselineError as exc:
            raise RealAgencyPartitionError(str(exc)) from exc
        if frame["has_cadt_predicted"].ne(0).any() or frame["has_human_rating"].ne(1).any() or set(frame["split"]) != {"train"}:
            raise RealAgencyPartitionError(f"{agency} client is not human training only")
        clients[client_id] = frame
        counts = frame["y_encoded"].value_counts().to_dict(); total = len(frame)
        summaries.append({"client_id": client_id, "agency": agency, "total_rows": total,
            **{f"tier_{tier + 1}_count": int(counts.get(tier, 0)) for tier in range(3)},
            **{f"tier_{tier + 1}_proportion": (float(counts.get(tier, 0)) / total if total else 0.0) for tier in range(3)},
            "source_rating_records": source_summary["source_rating_records"],
            "same_tier_duplicate_records_collapsed": source_summary["same_tier_duplicate_records_collapsed"]})
        for row in frame[["project_group_id", "y_encoded", "rating_record_count"]].to_dict(orient="records"):
            source_rows = eligible_ratings.loc[
                eligible_ratings["agency"].fillna("").astype(str).str.strip().str.lower().eq(agency)
                & eligible_ratings["match_group_id"].astype(str).eq(str(row["project_group_id"]))]
            provenance_columns = [name for name in ("source_rating_field", "original_rating", "normalized_rating",
                "harmonized_tier", "target_tier_num", "mapping_rule_id", "source_file") if name in source_rows]
            provenance = source_rows[provenance_columns].where(pd.notna(source_rows[provenance_columns]), None).to_dict(orient="records")
            observation_rows.append({"client_id": client_id, "agency": agency, **row,
                "agency_original_rating_count": len(source_rows),
                "source_rating_records_json": json.dumps(provenance, sort_keys=True, ensure_ascii=False), "split": "train",
                "representation": "one_collapsed_observation_for_this_rating_agency"})
    observations = pd.DataFrame(observation_rows).sort_values(["project_group_id", "agency"], kind="stable").reset_index(drop=True)
    train_groups = set(registry.loc[registry["split"].eq("train"), "project_group_id"].astype(str))
    evaluation_groups = set(registry.loc[registry["split"].isin(["validation", "test"]), "project_group_id"].astype(str))
    observed_groups = set(observations["project_group_id"].astype(str))
    if not observed_groups.issubset(train_groups) or observed_groups & evaluation_groups:
        raise RealAgencyPartitionError("An agency training project crosses the global validation/test boundary")
    rating_with_split = eligible_ratings.copy(); rating_with_split["agency"] = rating_with_split["agency"].str.strip().str.lower()
    rating_with_split = rating_with_split.merge(registry[["project_group_id", "split"]], left_on="match_group_id",
        right_on="project_group_id", how="left", validate="many_to_one")
    audit_rows = []
    for group_id, group in rating_with_split.groupby("project_group_id", sort=True):
        agencies = sorted(group["agency"].unique()); split = group["split"].iloc[0]
        included = sorted(observations.loc[observations["project_group_id"].astype(str).eq(str(group_id)), "agency"].unique())
        expected_included = agencies if split == "train" else []
        if included != expected_included:
            raise RealAgencyPartitionError(f"Multi-agency representation mismatch for project {group_id}")
        tiers = {agency: sorted(group.loc[group["agency"].eq(agency), "target_tier_num"].astype(int).unique().tolist()) for agency in agencies}
        audit_rows.append({"project_group_id": group_id, "global_split": split,
            "rating_agencies": json.dumps(agencies, separators=(",", ":")), "agency_count": len(agencies),
            "is_multi_agency": len(agencies) > 1, "source_rating_record_count": len(group),
            "agency_tiers": json.dumps(tiers, sort_keys=True, separators=(",", ":")),
            "training_clients_containing_project": json.dumps(included, separators=(",", ":")),
            "representation_rule": policy["multi_agency_representation"]})
    audit = pd.DataFrame(audit_rows); summary_frame = pd.DataFrame(summaries).sort_values("client_id").reset_index(drop=True)
    summary = {"policy_id": policy["policy_id"], "partition_family": "real_agency", "seed": int(seed),
        "client_count": 3, "human_only": True, "cadt_rows": 0,
        "source_split_version": policy.get("source_split_version"),
        "source_dataset_version": policy.get("source_dataset_version"),
        "out_of_scope_unresolved_rating_groups": len(out_of_scope),
        "out_of_scope_unresolved_rating_records": int(rating_records["match_group_id"].astype(str).isin(out_of_scope).sum()),
        "unique_training_project_groups": len(observed_groups), "agency_training_observations": len(observations),
        "multi_agency_training_groups": int(audit.loc[audit["global_split"].eq("train"), "is_multi_agency"].sum()),
        "validation_group_count": int(registry["split"].eq("validation").sum()),
        "test_group_count": int(registry["split"].eq("test").sum()),
        "training_group_ids_sha256": _hash_ids(pd.Series(sorted(train_groups))),
        "validation_group_ids_sha256": _hash_ids(registry.loc[registry["split"].eq("validation"), "project_group_id"]),
        "locked_test_group_ids_sha256": _hash_ids(registry.loc[registry["split"].eq("test"), "project_group_id"]),
        "agencies": summary_frame.to_dict(orient="records")}
    return clients, observations, audit, summary_frame, summary


def write_real_agency_partitions(*, clients: dict[int, pd.DataFrame], observations: pd.DataFrame,
        multi_agency_audit: pd.DataFrame, agency_summary: pd.DataFrame, summary: dict[str, Any],
        output_directory: Path, config: dict[str, Any] | None = None) -> dict[str, Path]:
    policy = config or load_real_agency_partition_config()
    if output_directory.exists(): raise FileExistsError(f"Refusing to overwrite real-agency bundle: {output_directory}")
    if set(clients) != {0, 1, 2}: raise RealAgencyPartitionError("Exactly three real agency clients are required")
    output_directory.mkdir(parents=True, exist_ok=False); client_dir = output_directory / policy["outputs"]["clients_directory"]; client_dir.mkdir()
    paths = {}
    for item in policy["clients"]:
        client_id, agency = item["client_id"], item["agency"]; paths[f"client_{client_id}"] = client_dir / f"{client_id}_{agency}_human_train.csv"
        clients[client_id].to_csv(paths[f"client_{client_id}"], index=False, lineterminator="\n")
    for key, frame, filename in (("observations", observations, policy["outputs"]["agency_observation_registry"]),
        ("multi_agency_audit", multi_agency_audit, policy["outputs"]["multi_agency_audit"]),
        ("agency_summary", agency_summary, policy["outputs"]["agency_summary_csv"])):
        paths[key] = output_directory / filename; frame.to_csv(paths[key], index=False, lineterminator="\n")
    paths["summary"] = output_directory / policy["outputs"]["summary_json"]
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    paths["locked_evaluation"] = output_directory / policy["outputs"]["locked_evaluation_reference"]
    paths["locked_evaluation"].write_text(json.dumps({"validation_loaded_as_training": False,
        "test_loaded_as_training": False, "validation_group_count": summary["validation_group_count"],
        "test_group_count": summary["test_group_count"], "validation_group_ids_sha256": summary["validation_group_ids_sha256"],
        "locked_test_group_ids_sha256": summary["locked_test_group_ids_sha256"]}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    paths["config"] = output_directory / policy["outputs"]["configuration_snapshot"]
    paths["config"].write_text(json.dumps(policy, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if "hash_manifest" in policy["outputs"]:
        paths["hashes"] = output_directory / policy["outputs"]["hash_manifest"]
        paths["hashes"].write_text(json.dumps({"algorithm": "sha256", "outputs": {
            name: {"path": path.relative_to(output_directory).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for name, path in paths.items() if name != "hashes"
        }}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return paths
