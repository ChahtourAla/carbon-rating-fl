"""Summary verifier failure modes; no fitting or access to scientific test data."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/verify_paper_evidence.py"
spec = importlib.util.spec_from_file_location("evidence_verifier", SCRIPT)
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def refresh(root):
    m = json.loads((root / "manifest.json").read_text())
    m["files"] = {str(p.relative_to(root)).replace("\\", "/"): verifier.digest(p)
                  for p in root.rglob("*") if p.is_file() and p.name != "manifest.json"}
    (root / "manifest.json").write_text(json.dumps(m))


@pytest.fixture
def bundle(tmp_path):
    (tmp_path / "results").mkdir()
    write_csv(tmp_path / "results/per_seed_metrics.csv", [
        dict(experiment="Example", seed=s, split="test", macro_f1=f) for s, f in [(42, .4), (123, .6)]])
    write_csv(tmp_path / "results/aggregate_metrics.csv", [dict(experiment="Example", split="test",
        complete=True, observed_seeds=2, expected_seeds=2, macro_f1_mean=.5, macro_f1_sample_sd=2**.5/10)])
    (tmp_path / "results/student_budgets.json").write_text(json.dumps([
        dict(experiment="Example", seed=s) for s in [42, 123]]))
    for name in ["results/feature_inventory.csv", "label_mapping.json", "TREE_UPDATES.md", "REPRODUCE.md", "README.md"]:
        (tmp_path / name).write_text("fixture")
    (tmp_path / "manifest.json").write_text(json.dumps(dict(schema=1, seeds=[42, 123], methods=["Example"])))
    refresh(tmp_path)
    return tmp_path


def test_valid_package(bundle):
    assert verifier.verify(bundle)["status"] == "PASS"


@pytest.mark.parametrize("operation", ["modify", "remove"])
def test_detects_changed_or_missing_file(bundle, operation):
    p = bundle / "README.md"
    if operation == "modify":
        p.write_text("changed")
    else:
        p.unlink()
    with pytest.raises(ValueError, match="Missing or modified"):
        verifier.verify(bundle)


@pytest.mark.parametrize("name", ["../outside", "C:/outside", "nested/../../outside", "..\\outside"])
def test_rejects_manifest_path_escape(bundle, name):
    with pytest.raises(ValueError, match="Unsafe"):
        verifier.safe_path(bundle, name)


@pytest.mark.parametrize("change", ["omit", "duplicate", "wrong_split", "nonfinite"])
def test_rejects_semantically_invalid_results_even_with_updated_hash(bundle, change):
    p = bundle / "results/per_seed_metrics.csv"
    rows = verifier.read_csv(p)
    if change == "omit": rows.pop()
    if change == "duplicate": rows.append(rows[0])
    if change == "wrong_split": rows[0]["split"] = "validation"
    if change == "nonfinite": rows[0]["macro_f1"] = "nan"
    write_csv(p, rows)
    refresh(bundle)
    with pytest.raises(ValueError):
        verifier.verify(bundle)


def test_recomputes_sample_sd(bundle):
    p = bundle / "results/aggregate_metrics.csv"
    rows = verifier.read_csv(p)
    rows[0]["macro_f1_sample_sd"] = .1  # Population SD would be wrong here.
    write_csv(p, rows)
    refresh(bundle)
    with pytest.raises(ValueError, match="Aggregate mismatch"):
        verifier.verify(bundle)


def test_requires_settings_for_every_seed(bundle):
    (bundle / "results/student_budgets.json").write_text("[]")
    refresh(bundle)
    with pytest.raises(ValueError, match="Model-setting coverage"):
        verifier.verify(bundle)


@pytest.fixture
def builder(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("evidence_builder", SCRIPT.parent / "build_paper_evidence.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_portable_settings_keep_parameters_but_remove_checkout_identity(builder):
    value = {"nested": [{"path": str(builder.ROOT / "metadata/model.json"), "eta": .03, "depth": 5}]}
    result = builder.portable_metadata(value)
    assert str(builder.ROOT) not in json.dumps(result)
    assert result["nested"][0]["path"].startswith("<workspace>")
    assert result["nested"][0]["eta"] == .03
    assert result["nested"][0]["depth"] == 5


def test_builder_refuses_existing_output_before_reading_inputs(builder, tmp_path):
    with pytest.raises(ValueError, match="never overwritten"):
        builder.build("absent", "absent", "absent", tmp_path, tmp_path / "provenance.json", "absent")
