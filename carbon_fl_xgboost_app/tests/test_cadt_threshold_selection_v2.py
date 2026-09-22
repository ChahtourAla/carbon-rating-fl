from pathlib import Path
import json, pytest
import carbon_fl_xgboost.cadt_threshold_selection_v2 as module

SEEDS = [42, 123, 2026, 777, 1001]

def candidate(candidate_id, confidence):
    return {"candidate_id": candidate_id, "rationale": "predeclared scientific candidate",
        "thresholds": {"minimum_teacher_confidence": confidence,
        "minimum_prediction_margin": .2, "minimum_reliability": .5}}

def test_catalog_requires_explicit_approval(tmp_path: Path):
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps({"schema_version":"1.0", "catalog_id":"cadt_threshold_candidates_v1",
        "approval_status":"pending_research_team_approval", "seeds":SEEDS,
        "candidates":[candidate("a",.6),candidate("b",.7)]}), encoding="utf-8")
    with pytest.raises(ValueError, match="approval"): module.load_approved_threshold_catalog(path)

def test_threshold_selection_uses_mean_across_all_seeds(tmp_path: Path, monkeypatch):
    def artifact(path, repo_root):
        name = Path(path).stem; seed = int(name.split("_")[-1]); better = "better" in name
        score = .8 if better else .6
        return {"scenario":"cadt_augmented_federated", "final_test_evaluated":False,
            "trial_config":{"run_config":{"seed":seed}},
            "selected_validation_metrics":{"val_f1_macro":score,"val_accuracy":score}}
    monkeypatch.setattr(module, "validate_frozen_artifact", artifact)
    candidates=[]
    for name, confidence in (("better",.7),("other",.8)):
        item=candidate(name,confidence)
        item["frozen_artifacts"]={str(seed):f"{name}_{seed}" for seed in SEEDS}
        candidates.append(item)
    manifest=tmp_path/"manifest.json"
    manifest.write_text(json.dumps({"selection_source":"human_validation_only","final_test_accessed":False,
        "seeds":SEEDS,"candidates":candidates}),encoding="utf-8")
    result=module.select_threshold_candidate(tmp_path,manifest,tmp_path/"selected.json")
    assert result["selected_candidate_id"]=="better"
    assert len(result["candidates"][0]["seed_results"])==5

def test_threshold_selection_refuses_overwrite(tmp_path: Path):
    manifest=tmp_path/"manifest.json"; manifest.write_text("{}",encoding="utf-8")
    output=tmp_path/"selected.json"; output.write_text("{}",encoding="utf-8")
    with pytest.raises(FileExistsError): module.select_threshold_candidate(tmp_path,manifest,output)
