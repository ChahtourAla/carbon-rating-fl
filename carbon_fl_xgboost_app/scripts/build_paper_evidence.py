"""Package existing summary evidence; never train, predict, or access test records.

Requires the completed diagnostic run, selected saved analysis, and the paper's
publication summaries. Output must be new. Absolute provenance stays outside the
portable package. Review provider terms before redistributing any package.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
from pathlib import Path
import shutil

from verify_paper_evidence import digest, read_csv, verify

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "carbon_fl_xgboost_app"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def portable_metadata(value):
    """Retain scientific settings, replace this checkout's absolute path prefix."""
    if isinstance(value, dict):
        return {k: portable_metadata(v) for k, v in value.items()}
    if isinstance(value, list):
        return [portable_metadata(v) for v in value]
    if isinstance(value, str):
        return value.replace(str(ROOT), "<workspace>").replace(ROOT.as_posix(), "<workspace>")
    return value


def build(run, analysis, paper, output, provenance, names_path):
    run, analysis, paper, output, provenance = [Path(p).resolve() for p in (run, analysis, paper, output, provenance)]
    if output.exists() or provenance.exists():
        raise ValueError("Use new output and provenance paths; existing evidence is never overwritten")
    if not analysis.resolve().is_relative_to(run.resolve()):
        raise ValueError("Analysis must belong to the specified run")
    source_files = {}

    def record(path):
        source_files[str(path.resolve())] = digest(path)

    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    record(run / "manifest.json")
    config = manifest["configuration"]
    seeds = config["seeds"]
    names = json.loads(Path(names_path).read_text(encoding="utf-8"))
    experiments = {e["id"] for e in config["experiments"]}
    if set(names) != experiments or len(set(names.values())) != len(names):
        raise ValueError("Method names must uniquely cover the frozen experiment configuration")
    record(Path(names_path))
    publication = paper / "supplementary/diagnostic_results"
    original = [r for r in read_csv(analysis / "per_seed_metrics.csv") if not r["experiment"].startswith("reference__")]
    published = read_csv(publication / "per_seed_metrics.csv")
    original_by_pair = {(names[r["experiment"]], int(r["seed"])): r for r in original}
    if len(original_by_pair) != len(original) or len(published) != len(original):
        raise ValueError("Duplicate or incomplete source/publication results")
    for row in published:
        source = original_by_pair[(row["experiment"], int(row["seed"]))]
        for key, value in source.items():
            if key == "experiment":
                continue
            if row.get(key) == value:
                continue
            try:
                same = abs(float(row[key]) - float(value)) <= 1e-12
            except (ValueError, KeyError):
                same = False
            if not same:
                raise ValueError(f"Publication/source mismatch: {row['experiment']} {key}")
    record(analysis / "per_seed_metrics.csv")
    # Check recorded completion, not just folder existence. No prediction files are opened.
    checked = 0
    for experiment in sorted(experiments):
        for seed in seeds:
            for family in ("models", "evaluation"):
                parent = run / family / experiment / f"seed_{seed}"
                status_path = parent / "status.json"
                if not status_path.exists() and family == "evaluation":
                    parent = run / "evaluations" / experiment / f"seed_{seed}"
                    status_path = parent / "status.json"
                status = json.loads(status_path.read_text(encoding="utf-8"))
                if status["status"] != "complete" or not status.get("outputs"):
                    raise ValueError(f"Incomplete source: {experiment}/{seed}/{family}")
                record(status_path)
                # Verify small metadata and settings; models/predictions remain private.
                for relative, expected in status["outputs"].items():
                    p = parent / relative
                    if p.name in {"frozen.json", "history.csv", "training_summary.json", "test_metrics.json"}:
                        if digest(p) != expected:
                            raise ValueError(f"Changed source metadata: {p.name}")
                        record(p)
                checked += 1
    output.mkdir(parents=True)
    (output / "results").mkdir()
    # Explicit summary allowlist; never recursively copy experiment directories.
    summaries = ["aggregate_metrics.csv", "per_seed_metrics.csv", "paired_differences.csv",
                 "paired_summary.csv", "confidence_intervals.csv", "agreement.csv",
                 "agreement_bezero_calyx.csv", "agreement_bezero_sylvera.csv", "agreement_calyx_sylvera.csv",
                 "feature_inventory.csv", "all_feature_missingness.csv", "student_budgets.json",
                 "training_counts.json", "auxiliary_volume_weights.csv", "central_teacher_quality.json",
                 "selected_baselines_final_test_all_seed_results.csv",
                 "selected_baselines_final_test_mean_std.csv", "selected_baselines_final_test_per_tier_metrics.csv"]
    for seed in seeds:
        summaries += [f"teacher_quality_seed_{seed}.json", f"teacher_quantiles_seed_{seed}.csv",
                      f"retention_groups_seed_{seed}.csv"]
    for name in summaries:
        source = publication / name
        record(source)
        shutil.copyfile(source, output / "results" / name)
    mapping_path = ROOT / "configs/label_harmonization_v1.json"
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    record(mapping_path)
    clean = {"normalization": mapping["normalization"], "agencies": {}}
    for agency, policy in mapping["agencies"].items():
        clean["agencies"][agency] = {
            "rating_field_precedence": policy["rating_field_precedence"],
            "informational_unused_fields": policy["informational_unused_fields"],
            "exact_original_match_required": policy["exact_original_match_required"],
            "entries": [{k: e[k] for k in ("source_rating_field", "original_rating", "normalized_rating",
                                          "harmonized_tier", "excluded", "exclusion_reason")} for e in policy["entries"]]}
    clean["binary_task"] = "Collapse Tier 1 versus Tiers 2/3 before within-agency conflict checks and majority consensus. Unresolved ties/conflicts are excluded. This is a different task; no six-class Calyx target is available."
    write_json(output / "label_mapping.json", clean)
    audit_status = json.loads((run / "audit/status.json").read_text(encoding="utf-8"))
    audit = Path(audit_status["attempt"])
    for name in ("exact_search_catalogues.json", "reference_selected_settings.csv"):
        source = audit / name
        expected = audit_status["outputs"][str(source.relative_to(run / "audit"))]
        if digest(source) != expected:
            raise ValueError(f"Changed audit evidence: {name}")
        record(source)
        if name == "exact_search_catalogues.json":
            write_json(output / "results" / name, portable_metadata(json.loads(source.read_text(encoding="utf-8"))))
        else:
            rows = read_csv(source)
            for row in rows:
                row["configuration"] = json.dumps(portable_metadata(json.loads(row["configuration"])), sort_keys=True)
            with (output / "results" / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    # Verbatim function excerpts with hashes; inspection material, not an executable fork.
    (output / "implementation").mkdir()
    functions = {
        "diagnostics/modeling.py": {"encoders", "train"},
        "task.py": {"local_boost_and_slice", "local_boost_full_model"},
        "multiclass_fedxgb_bagging.py": {"_parse_and_validate_model", "_assert_compatible", "_aggregate_multiclass_bagging"},
        "diagnostics/data.py": {"binary_targets"},
    }
    excerpts = []
    for relative, wanted in functions.items():
        source = APP / "carbon_fl_xgboost" / relative
        text = source.read_text(encoding="utf-8")
        record(source)
        found = set()
        for node in ast.parse(text).body:
            if isinstance(node, ast.FunctionDef) and node.name in wanted:
                name = f"implementation/{node.name}.py.txt"
                (output / name).write_text(ast.get_source_segment(text, node) + "\n", encoding="utf-8")
                excerpts.append({"function": node.name, "file": name, "source_sha256": digest(source)})
                found.add(node.name)
        if found != wanted:
            raise ValueError(f"Missing implementation excerpt: {wanted - found}")
    write_json(output / "implementation/index.json", excerpts)
    templates = ROOT / "docs/paper_evidence"
    for name in ("README.md", "TREE_UPDATES.md", "REPRODUCE.md"):
        shutil.copyfile(templates / name, output / name)
        record(templates / name)
    shutil.copyfile(APP / "scripts/verify_paper_evidence.py", output / "verify_paper_evidence.py")
    # The staged training guide is documentation only; no commands are executed.
    guide = ROOT / "docs/DIAGNOSTICS_RUN_GUIDE.md"
    record(guide)
    (output / "FULL_RUN_GUIDE.md").write_text(
        guide.read_text(encoding="utf-8").replace(str(ROOT), r"C:\research\DATA"), encoding="utf-8")
    write_json(output / "manifest.json", {
        "schema": 1, "seeds": seeds, "methods": sorted(names.values()),
        "source_completion_records_checked": checked,
        "access": "Summary-only local companion package; no public hosting or redistribution permission asserted.",
        "files": {str(p.relative_to(output)).replace("\\", "/"): digest(p)
                  for p in sorted(output.rglob("*")) if p.is_file()}})
    result = verify(output)
    provenance.parent.mkdir(parents=True, exist_ok=True)
    write_json(provenance, {"sources": source_files, "verification": result,
                            "notice": "Local audit only; contains absolute source paths. Do not include in anonymous package."})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "analysis", "paper", "output", "provenance", "names"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(build(args.run, args.analysis, args.paper, args.output, args.provenance, args.names), indent=2))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"Evidence build failed: {error}\n")


if __name__ == "__main__":
    main()
