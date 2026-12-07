import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from carbon_fl_xgboost.diagnostics.common import (predictions, aligned, task, completed, read, validate_predictions)
from carbon_fl_xgboost.diagnostics.analysis import bootstrap, agreement
from carbon_fl_xgboost.diagnostics.data import binary_targets
from carbon_fl_xgboost.diagnostics.modeling import FixedHashEncoder, encoders, assert_isolation, train
from carbon_fl_xgboost.diagnostics.runner import selected, status_rows


def prediction(labels=(0,1,2,1),pred=(0,0,2,1)):
    frame=pd.DataFrame({"project_group_id":[f"p{i}" for i in range(len(labels))],"y_encoded":labels})
    prob=np.eye(3)[list(pred)]*.8+.2/3
    return predictions(frame,prob,seed=42,experiment="a",split="validation",lineage="test")


def test_pair_alignment_reorders_and_rejects_target_changes():
    a=prediction();b=a.iloc[::-1].copy()
    x,y=aligned(a,b);assert x.project_id.tolist()==y.project_id.tolist()
    b.loc[b.index[0],"true_label"]=0
    with pytest.raises(ValueError,match="identical"):aligned(a,b)


def test_invalid_probabilities_duplicates_and_order():
    a=prediction();a.loc[0,"probability_0"]=np.nan
    with pytest.raises(ValueError):validate_predictions(a)
    a=prediction();a.loc[1,"project_id"]=a.loc[0,"project_id"]
    with pytest.raises(ValueError,match="Duplicate"):validate_predictions(a)
    a=prediction();a.loc[0,"predicted_label"]=2
    with pytest.raises(ValueError,match="mismatch"):validate_predictions(a)


def test_bootstrap_paired_identical_zero_and_repeatable():
    a=prediction()
    result=bootstrap(a,a,repetitions=50,seed=12)
    assert all(r["estimate"]==r["ci_low"]==r["ci_high"]==0 for r in result)
    assert bootstrap(a,repetitions=50,seed=12)==bootstrap(a,repetitions=50,seed=12)


def test_bootstrap_f1_includes_false_positives_and_empty_class():
    a=prediction(labels=(0,1,1,2),pred=(0,0,0,2))
    row=bootstrap(a,repetitions=50)[1]
    assert row["estimate"]==pytest.approx(.5) # recall=1 but two false positives
    a=prediction(labels=(1,1,2,2),pred=(1,1,2,2))
    assert bootstrap(a,repetitions=10)[1]["estimate"]==0


def test_task_resume_hash_failure_and_incompatible_config(tmp_path):
    with task(tmp_path/"job","one") as work:(work/"result.txt").write_text("ok")
    with task(tmp_path/"job","one") as work:assert work is None
    with pytest.raises(ValueError,match="Incompatible"):
        with task(tmp_path/"job","two"):pass
    (completed(tmp_path/"job")/"result.txt").write_text("changed")
    with pytest.raises(ValueError,match="changed"):completed(tmp_path/"job")


def test_failed_attempt_preserved_and_retried(tmp_path):
    with pytest.raises(RuntimeError):
        with task(tmp_path/"job","same") as work:
            (work/"partial.txt").write_text("partial");raise RuntimeError("interrupted")
    assert read(tmp_path/"job/status.json")["status"]=="failed"
    with task(tmp_path/"job","same") as work:(work/"complete.txt").write_text("ok")
    assert len(list((tmp_path/"job/attempts").iterdir()))==2


def test_encoder_layout_local_medians_and_unknown_categories():
    a=pd.DataFrame({"n":[1.,np.nan],"cat":["a","b"]})
    b=pd.DataFrame({"n":[100.,np.nan],"cat":["b","a"]})
    local,evaluation=encoders({"a":a,"b":b},pd.concat([a,b]),["n"],["cat"],"hash_local",32)
    probe=pd.DataFrame({"n":[np.nan],"cat":["unseen"]})
    x=local["a"].transform(probe).toarray();y=local["b"].transform(probe).toarray()
    assert x.shape==y.shape==(1,33)
    np.testing.assert_array_equal(x[:,1:],y[:,1:])
    assert x[0,0]==1 and y[0,0]==100 and evaluation.transform(probe).toarray()[0,0]==0


def test_train_validation_and_test_isolation():
    a=pd.DataFrame({"project_group_id":["a"],"split":["train"]})
    v=pd.DataFrame({"project_group_id":["v"]})
    assert_isolation({"a":a},v,["t"])
    with pytest.raises(ValueError):assert_isolation({"a":a},v,["a"])
    with pytest.raises(ValueError):assert_isolation({"a":a},v,["v"])


def test_binary_remaps_before_consensus():
    r=pd.DataFrame({"match_group_id":["p","p","q","q"],"agency":["a","b","a","b"],"target_tier_num":[2,3,1,3]})
    targets,_=binary_targets(r);targets=targets.set_index("project_id")
    assert targets.loc["p","resolved"] and targets.loc["p","label"]==1
    assert not targets.loc["q","resolved"]


def test_agreement_excludes_same_agency_conflicts(tmp_path):
    r=pd.DataFrame({"match_group_id":["p","p","p","q","q","q"],"agency":["a","a","b","a","b","c"],"target_tier_num":[1,2,1,2,2,2]})
    agreement(r,tmp_path)
    report=read(tmp_path/"agreement.json")
    assert report["three_agency_complete_projects"]==1
    assert pd.read_csv(tmp_path/"same_agency_conflicts.csv").shape[0]==1


def test_dependency_closure_and_invalid_selection():
    cfg={"experiments":[{"id":"base","group":"a","baseline":None},{"id":"child","group":"b","baseline":"base"}]}
    assert [s["id"] for s in selected(cfg,"b")]==["base","child"]
    with pytest.raises(ValueError):selected(cfg,experiments="missing")


def test_missing_seeds_remain_visible(tmp_path):
    cfg={"seeds":[42,123],"experiments":[{"id":"a","group":"g"}]}
    rows=status_rows(cfg,tmp_path)
    assert len(rows)==2 and all(r["models"]==r["evaluation"]=="missing" for r in rows)


def test_frozen_evaluation_and_reference_export_on_synthetic_data(tmp_path,monkeypatch):
    from carbon_fl_xgboost.diagnostics import runner
    from carbon_fl_xgboost.diagnostics.common import write, digest
    import xgboost as xgb
    import joblib
    f=pd.DataFrame({"project_group_id":[f"train{i}" for i in range(24)],"n":np.arange(24,dtype=float),
                    "cat":["x"]*24,"y_encoded":np.arange(24)%3,"sample_weight":1.,"split":"train"})
    val=f.copy();val["project_group_id"]=[f"val{i}" for i in range(24)];val["split"]="validation"
    test=f.copy();test["project_group_id"]=[f"test{i}" for i in range(24)];test["split"]="test"
    encoder=FixedHashEncoder(["n"],["cat"],8)
    spec={"id":"synthetic","strategy":"bagging","target":"three"}
    cfg={"execution_config":"execution.json","training":{"parameters":{"eta":.1,"max_depth":2,"nthread":1,"base_score":.5},
        "cycles":2,"local_rounds":1,"minimum_cycles":1,"patience":2},"seeds":[42],"reference_run":"reference"}
    manifest={"signature":"synthetic"}
    monkeypatch.setattr(runner,"ROOT",tmp_path);write(tmp_path/"execution.json",{})
    monkeypatch.setattr(runner,"prepare",lambda *args:({"a":f},val,{"a":encoder},encoder,3))
    calls=[]
    def locked(*args):calls.append("test");return test
    monkeypatch.setattr(runner,"load_locked_test_frame",locked)
    runner.train_one(cfg,manifest,tmp_path/"run",spec,42)
    assert not calls
    runner.evaluate_one(cfg,manifest,tmp_path/"run",spec,42)
    assert calls==["test"]
    out=completed(tmp_path/"run/evaluation/synthetic/seed_42")
    assert pd.read_csv(out/"test_predictions.csv").project_id.str.startswith("test").all()
    runner.evaluate_one(cfg,manifest,tmp_path/"run",spec,42)
    assert len(calls)==1 # resume doesn't reload holdout
    source=completed(tmp_path/"run/models/synthetic/seed_42")
    model=xgb.Booster();model.load_model(source/"model.json")
    prob=model.predict(xgb.DMatrix(encoder.transform(test)))
    entry={"seed":42,"experiment_family":"centralized","method":"xgboost","partition":"centralized","model_sha256":digest(source/"model.json")}
    write(tmp_path/"reference/final_evaluation_manifest_v7.json",{"configurations":[entry]})
    from carbon_fl_xgboost.diagnostics.common import metrics
    write(tmp_path/"reference/final/centralized/xgboost/centralized/seed_42/final_test_result.json",
          {"metrics":{"metrics":metrics(test.y_encoded,prob.argmax(1),3)}})
    monkeypatch.setattr(runner,"reference_entry",lambda *args:entry)
    monkeypatch.setattr(runner,"frozen_probabilities",lambda *args:prob)
    runner.export_reference(cfg,manifest,tmp_path/"run")
    out=completed(tmp_path/"run/reference/reference__centralized__xgboost/seed_42")
    assert (out/"test_access.json").exists()


def test_bootstrap_refuses_multiple_overlapping_seeds():
    a=prediction();b=a.copy();b["seed"]=123
    with pytest.raises(ValueError,match="one seed"):bootstrap(pd.concat([a,b]),repetitions=10)


@pytest.mark.parametrize("strategy",["central","bagging","cyclic"])
@pytest.mark.parametrize("classes",[2,3])
def test_small_training_supports_all_strategies_and_class_orders(strategy,classes):
    f=pd.DataFrame({"n":np.arange(24,dtype=float),"cat":["x"]*24,"y_encoded":np.arange(24)%classes,"sample_weight":1.})
    clients={"a":f} if strategy=="central" else {"a":f.iloc[:12],"b":f.iloc[12:]}
    encoder=FixedHashEncoder(["n"],["cat"],8)
    policy={"parameters":{"eta":.1,"max_depth":2,"nthread":1,"base_score":.5,"tree_method":"hist"},
            "cycles":2,"local_rounds":1,"minimum_cycles":1,"patience":2}
    model,history=train(clients,f,{k:encoder for k in clients},encoder,policy,42,strategy,classes)
    assert len(history)==2 and int(json.loads(model.save_config())["learner"]["learner_model_param"]["num_class"])==classes
