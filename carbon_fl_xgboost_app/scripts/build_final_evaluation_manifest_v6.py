"""Build the immutable v6 final-evaluation manifest without loading test data."""
from __future__ import annotations
import argparse, hashlib, json
from datetime import datetime, timezone
from pathlib import Path

SEEDS = [42, 123, 2026, 777, 1001]

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()

def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--source-run", type=Path, required=True)
    p.add_argument("--preprocessing-root", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(); source = a.source_run.resolve()
    if a.output.exists(): raise FileExistsError(a.output)
    rows = []
    def add(family, method, partition, seed, frozen):
        frozen = Path(frozen).resolve(); payload = json.loads(frozen.read_text(encoding="utf-8"))
        model = Path(payload["model_path"])
        if not frozen.is_relative_to(source): raise ValueError(f"Frozen artifact outside this run: {frozen}")
        if not model.is_absolute(): model = (source.parents[3] / model).resolve()
        prep = (a.preprocessing_root / f"seed_{seed}" / "preprocessor.joblib").resolve()
        if payload.get("final_test_evaluated") is not False: raise ValueError(f"Already evaluated: {frozen}")
        if sha(model) != payload["model_sha256"]: raise ValueError(f"Model hash mismatch: {model}")
        rows.append({"experiment_family":family,"method":method,"partition":partition,"seed":seed,
          "frozen_configuration":str(frozen),"model_artifact":str(model),"model_sha256":sha(model),
          "preprocessor":str(prep),"preprocessor_sha256":sha(prep),
          "validation_selected_candidate":payload.get("selected_trial_id") or payload.get("best_round"),
          "final_test_accessed_before_evaluation":False})
    models=["logistic_regression","random_forest","lightgbm","catboost","xgboost"]
    for seed in SEEDS:
        for model in models: add("centralized",model,"centralized",seed,source/f"selection/centralized/{model}/seed_{seed}/frozen/frozen_configuration.json")
        for agency in ["calyx","bezero","sylvera"]: add("local",f"{agency}_local_xgboost","agency_local",seed,source/f"selection/local/{agency}/seed_{seed}/frozen/frozen_configuration.json")
        for strategy in ["fedxgb_bagging","fedxgb_cyclic"]:
            policy=json.loads((source/f"selection/federated_search/agency/{strategy}/seed_{seed}/selected_federated_policy.json").read_text(encoding="utf-8"))
            add("agency_federation",strategy,"agency",seed,policy["selected_candidate"]["frozen_artifact"])
            for partition in ["iid","dirichlet_alpha_1_0","dirichlet_alpha_0_5","dirichlet_alpha_0_1"]:
                add("controlled_federation",strategy,partition,seed,source/f"selection/federated_controlled/{partition}/{strategy}/seed_{seed}/frozen/frozen_configuration.json")
        for variant in ["human_only","human_raw_cadt","human_filtered_cadt","human_weighted_cadt","human_filtered_weighted_cadt"]:
            add("cadt",variant,"agency_with_cadt",seed,source/f"selection/cadt_ablations/{variant}/seed_{seed}/frozen/frozen_configuration.json")
        add("cadt","final_confidence_reliability_aware","agency_with_cadt",seed,source/f"selection/cadt/final_confidence_reliability_aware/seed_{seed}/frozen/frozen_configuration.json")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({"schema_version":"final_evaluation_manifest_v6","created_at_utc":datetime.now(timezone.utc).isoformat(),"source_run":str(source),"final_test_accessed":False,"configuration_count":len(rows),"configurations":rows},indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(f"{len(rows)} configurations -> {a.output.resolve()}")
if __name__ == "__main__": main()
