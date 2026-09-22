"""Reproducible, read-only agency heterogeneity analysis."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


class AgencyHeterogeneityError(ValueError):
    """Raised when analysis inputs or configuration are unsafe."""


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "analysis_version", "agencies", "raw_inputs", "mapped_records",
        "agency_column", "project_group_column", "tier_column",
        "distribution_fields", "date_field", "missing_tokens",
        "training_membership", "output_root", "overwrite_allowed",
    }
    missing = sorted(required - set(config))
    if missing:
        raise AgencyHeterogeneityError(f"Configuration lacks fields: {missing}")
    if config["overwrite_allowed"]:
        raise AgencyHeterogeneityError("This analysis must not permit overwrites.")
    if set(config["agencies"]) != set(config["raw_inputs"]):
        raise AgencyHeterogeneityError("raw_inputs must define exactly the configured agencies.")
    return config


def _missing_mask(series: pd.Series, missing_tokens: set[str]) -> pd.Series:
    text = series.astype("string").str.strip().str.casefold()
    return series.isna() | text.isin(missing_tokens)


def _distribution(
    frame: pd.DataFrame, agency_col: str, field: str, missing_tokens: set[str]
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for agency, part in frame.groupby(agency_col, sort=True):
        missing = _missing_mask(part[field], missing_tokens)
        observed = part.loc[~missing, field].astype(str).str.strip()
        counts = observed.value_counts(dropna=False, sort=False).sort_index()
        denominator = int(len(observed))
        for value, count in counts.items():
            rows.append({
                "agency": agency, "field": field, "value": value,
                "count": int(count),
                "proportion_among_observed": float(count / denominator) if denominator else None,
                "observed_rows": denominator,
                "missing_rows": int(missing.sum()),
            })
    return pd.DataFrame(rows, columns=[
        "agency", "field", "value", "count", "proportion_among_observed",
        "observed_rows", "missing_rows",
    ])


def _training_groups(repo_root: Path, config: dict[str, Any]) -> tuple[set[str] | None, str]:
    policy = config["training_membership"]
    relative = policy.get("split_assignment_registry")
    if not relative:
        return None, str(policy.get("status", "unavailable"))
    path = repo_root / relative
    if not path.exists():
        raise FileNotFoundError(f"Configured split registry does not exist: {path}")
    splits = pd.read_csv(path, dtype=str)
    group_col, split_col = policy["group_column"], policy["split_column"]
    if group_col not in splits or split_col not in splits:
        raise AgencyHeterogeneityError(
            f"Split registry requires columns {group_col!r} and {split_col!r}."
        )
    if policy.get("seed") is not None:
        if "seed" not in splits:
            raise AgencyHeterogeneityError("A seed was configured but the split registry has no seed column.")
        splits = splits[splits["seed"].astype(str) == str(policy["seed"])]
    selected = splits[split_col].astype(str).str.casefold() == str(policy["training_value"]).casefold()
    return set(splits.loc[selected, group_col].dropna().astype(str)), "available"


def _training_tables(repo_root: Path, config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    training = config.get("training_partitions")
    columns = ["seed", "agency", "training_rows", "training_projects"]
    tier_columns = ["seed", "agency", "tier", "count", "proportion"]
    if not training:
        return pd.DataFrame(columns=columns), pd.DataFrame(columns=tier_columns)
    summary_rows: list[dict[str, Any]] = []
    tier_rows: list[dict[str, Any]] = []
    expected_agencies = set(config["agencies"])
    for seed in training["seeds"]:
        seed_dir = repo_root / training["root"] / training["seed_directory_pattern"].format(seed=seed)
        summary = pd.read_csv(seed_dir / training["agency_summary_file"])
        observations = pd.read_csv(seed_dir / training["observation_registry_file"])
        if set(summary["agency"].astype(str)) != expected_agencies:
            raise AgencyHeterogeneityError(f"Seed {seed} does not contain exactly the configured agencies")
        if observations["project_group_id"].isna().any() or observations.duplicated(["agency", "project_group_id"]).any():
            raise AgencyHeterogeneityError(f"Seed {seed} contains invalid agency/project observations")
        observed_counts = observations.groupby("agency").size().to_dict()
        project_counts = observations.groupby("agency")["project_group_id"].nunique().to_dict()
        for row in summary.itertuples(index=False):
            agency = str(row.agency)
            if int(row.total_rows) != int(observed_counts.get(agency, 0)):
                raise AgencyHeterogeneityError(f"Seed {seed} summary does not reconcile for {agency}")
            summary_rows.append({
                "seed": int(seed), "agency": agency, "training_rows": int(row.total_rows),
                "training_projects": int(project_counts.get(agency, 0)),
            })
            for tier in (1, 2, 3):
                count = int(getattr(row, f"tier_{tier}_count"))
                actual = int((observations.loc[observations["agency"].eq(agency), "y_encoded"] == tier - 1).sum())
                if count != actual:
                    raise AgencyHeterogeneityError(f"Seed {seed} Tier {tier} does not reconcile for {agency}")
                tier_rows.append({
                    "seed": int(seed), "agency": agency, "tier": f"Tier {tier}", "count": count,
                    "proportion": float(count / row.total_rows) if row.total_rows else None,
                })
    return pd.DataFrame(summary_rows, columns=columns), pd.DataFrame(tier_rows, columns=tier_columns)


def build_tables(repo_root: Path, config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    agency_col = config["agency_column"]
    group_col = config["project_group_column"]
    tier_col = config["tier_column"]
    mapped = pd.read_csv(repo_root / config["mapped_records"], low_memory=False)
    required = {agency_col, group_col, tier_col, config["date_field"], *config["distribution_fields"].values()}
    missing_columns = sorted(required - set(mapped.columns))
    if missing_columns:
        raise AgencyHeterogeneityError(f"Mapped records lack columns: {missing_columns}")
    mapped[agency_col] = mapped[agency_col].astype("string").str.strip().str.casefold()
    agencies = list(config["agencies"])
    unexpected = sorted(set(mapped[agency_col].dropna()) - set(agencies))
    if unexpected:
        raise AgencyHeterogeneityError(f"Unexpected agencies in mapped records: {unexpected}")
    tokens = {str(value).strip().casefold() for value in config["missing_tokens"]}
    train_groups, training_status = _training_groups(repo_root, config)
    training_by_seed, training_tiers = _training_tables(repo_root, config)
    if len(training_by_seed):
        training_status = "available_in_training_by_seed_table"

    summaries: list[dict[str, Any]] = []
    for agency in agencies:
        raw = pd.read_csv(repo_root / config["raw_inputs"][agency], low_memory=False)
        part = mapped[mapped[agency_col] == agency]
        summaries.append({
            "agency": agency,
            "raw_rows": int(len(raw)),
            "mapped_rows": int(len(part)),
            "unique_projects": int(part[group_col].nunique(dropna=True)),
            "training_rows": (
                int(part[group_col].astype(str).isin(train_groups).sum())
                if train_groups is not None else None
            ),
            "training_rows_status": training_status,
        })
    summary = pd.DataFrame(summaries)

    distributions = pd.concat([
        _distribution(mapped, agency_col, field, tokens)
        for field in config["distribution_fields"].values()
    ], ignore_index=True)

    missingness_rows: list[dict[str, Any]] = []
    for agency in agencies:
        part = mapped[mapped[agency_col] == agency]
        for field in sorted(mapped.columns):
            count = int(_missing_mask(part[field], tokens).sum())
            missingness_rows.append({
                "agency": agency, "field": field, "total_rows": int(len(part)),
                "missing_count": count,
                "missing_rate": float(count / len(part)) if len(part) else None,
            })
    missingness = pd.DataFrame(missingness_rows)

    date_rows: list[dict[str, Any]] = []
    date_field = config["date_field"]
    for agency in agencies:
        part = mapped[mapped[agency_col] == agency]
        missing = _missing_mask(part[date_field], tokens)
        parsed = pd.to_datetime(
            part.loc[~missing, date_field], errors="coerce", utc=True, format="mixed"
        )
        invalid = int(parsed.isna().sum())
        valid = int(parsed.notna().sum())
        date_rows.append({
            "agency": agency, "total_rows": int(len(part)),
            "date_present_rows": int((~missing).sum()), "date_valid_rows": valid,
            "date_invalid_rows": invalid, "date_missing_rows": int(missing.sum()),
            "valid_date_coverage": float(valid / len(part)) if len(part) else None,
        })
    date_coverage = pd.DataFrame(date_rows)

    shared_rows: list[dict[str, Any]] = []
    for group_id, part in mapped.groupby(group_col, sort=True):
        represented = sorted(set(part[agency_col].dropna().astype(str)))
        if len(represented) < 2:
            continue
        agency_tiers = {
            agency: sorted(set(part.loc[part[agency_col] == agency, tier_col].dropna().astype(str)))
            for agency in represented
        }
        all_tiers = sorted({tier for values in agency_tiers.values() for tier in values})
        shared_rows.append({
            "project_group_id": group_id,
            "agencies": ";".join(represented),
            "agency_count": len(represented),
            "ratings_by_agency_json": json.dumps(agency_tiers, sort_keys=True),
            "harmonized_tiers": ";".join(all_tiers),
            "rating_disagreement": len(all_tiers) > 1,
        })
    shared = pd.DataFrame(shared_rows, columns=[
        "project_group_id", "agencies", "agency_count", "ratings_by_agency_json",
        "harmonized_tiers", "rating_disagreement",
    ])
    pair_rows: list[dict[str, Any]] = []
    from itertools import combinations
    for left, right in combinations(sorted(agencies), 2):
        mask = shared["agencies"].str.split(";").apply(lambda values: left in values and right in values) if len(shared) else pd.Series(dtype=bool)
        pair = shared.loc[mask]
        disagreements = int(pair["rating_disagreement"].sum()) if len(pair) else 0
        pair_rows.append({
            "agency_a": left, "agency_b": right, "shared_projects": int(len(pair)),
            "rating_disagreements": disagreements,
            "disagreement_rate": float(disagreements / len(pair)) if len(pair) else None,
        })
    return {
        "agency_summary": summary,
        "distributions": distributions,
        "missingness": missingness,
        "date_coverage": date_coverage,
        "shared_projects": shared,
        "agency_pair_overlap": pd.DataFrame(pair_rows),
        "training_by_seed": training_by_seed,
        "training_tier_distribution": training_tiers,
    }


def _json_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(frame.to_json(orient="records"))


def _markdown_table(frame: pd.DataFrame) -> str:
    def cell(value: Any) -> str:
        if pd.isna(value):
            return "NA"
        return str(value).replace("|", "\\|").replace("\n", " ")

    headers = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(cell(value) for value in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    )
    return "\n".join(lines)


def write_raw_tables(tables: dict[str, pd.DataFrame], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, frame in tables.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)
        (output_dir / f"{name}.json").write_text(
            json.dumps(_json_records(frame), indent=2, sort_keys=True), encoding="utf-8"
        )


def render_from_raw_tables(output_dir: Path, config: dict[str, Any]) -> None:
    """Generate human-facing products by reading the saved raw tables."""
    summary = pd.read_csv(output_dir / "agency_summary.csv")
    dates = pd.read_csv(output_dir / "date_coverage.csv")
    overlaps = pd.read_csv(output_dir / "agency_pair_overlap.csv")
    distributions = pd.read_csv(output_dir / "distributions.csv")
    missingness = pd.read_csv(output_dir / "missingness.csv")
    training = pd.read_csv(output_dir / "training_by_seed.csv")
    training_tiers = pd.read_csv(output_dir / "training_tier_distribution.csv")
    lines = [
        f"# Agency heterogeneity analysis: {config['analysis_version']}", "",
        "Missing values are reported separately and are never converted to zero.", "",
        "## Agency counts", "", _markdown_table(summary), "",
        "## Date coverage", "", _markdown_table(dates), "",
        "## Shared projects and rating disagreement", "", _markdown_table(overlaps), "",
        "## Agency training counts by seed", "", _markdown_table(training), "",
        "## Agency training Tier distributions", "", _markdown_table(training_tiers), "",
        "## Raw tables", "",
        "All distributions and missingness values are available in the paired CSV and JSON files in this directory.",
    ]
    (output_dir / "agency_heterogeneity_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    top_n = int(config.get("plots", {}).get("top_categories", 15))
    for field in config["distribution_fields"].values():
        subset = distributions[distributions["field"] == field]
        selected = subset.groupby("value")["count"].sum().nlargest(top_n).index
        plot = subset[subset["value"].isin(selected)].pivot_table(
            index="value", columns="agency", values="count", fill_value=0, aggfunc="sum"
        )
        ax = plot.sort_values(plot.columns.tolist(), ascending=False).plot.barh(figsize=(9, max(4, len(plot) * .3)))
        ax.set_title(f"{field} distribution (top {top_n})")
        ax.set_xlabel("Observed rows")
        ax.figure.tight_layout()
        ax.figure.savefig(output_dir / f"distribution_{field}.png", dpi=160)
        plt.close(ax.figure)
    featured = list(dict.fromkeys([*config["distribution_fields"].values(), config["date_field"]]))
    plot = missingness[missingness["field"].isin(featured)].pivot(
        index="field", columns="agency", values="missing_rate"
    )
    ax = plot.plot.bar(figsize=(10, 5))
    ax.set_ylabel("Missing rate")
    ax.set_title("Missingness by agency (missing is not zero)")
    ax.figure.tight_layout()
    ax.figure.savefig(output_dir / "missingness_by_agency.png", dpi=160)
    plt.close(ax.figure)
    if len(training_tiers):
        for seed, seed_rows in training_tiers.groupby("seed", sort=True):
            plot = seed_rows.pivot(index="agency", columns="tier", values="count")
            ax = plot.plot.bar(figsize=(8, 5))
            ax.set_ylabel("Training projects")
            ax.set_title(f"Agency training Tier distribution — seed {seed}")
            ax.figure.tight_layout()
            ax.figure.savefig(output_dir / f"training_tiers_seed_{seed}.png", dpi=160)
            plt.close(ax.figure)


def generate(repo_root: Path, config_path: Path, output_dir: Path | None = None) -> Path:
    config = load_config(config_path)
    destination = output_dir or repo_root / config["output_root"] / config["analysis_version"]
    tables = build_tables(repo_root, config)
    write_raw_tables(tables, destination)
    (destination / "analysis_config_snapshot.json").write_text(
        json.dumps(config, indent=2, sort_keys=True), encoding="utf-8"
    )
    render_from_raw_tables(destination, config)
    return destination
