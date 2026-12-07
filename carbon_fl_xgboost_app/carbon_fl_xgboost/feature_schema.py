"""Positive, leakage-safe predictive feature schema and dataset validation."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import pandas as pd
from .leakage_detector import assert_no_feature_leakage

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCHEMA = REPO_ROOT / "configs" / "feature_schema_v1.json"
ROLES = ["included_numeric", "included_categorical", "audit_only", "target", "identifier", "source_provenance", "evaluation_control", "excluded_missingness", "excluded_leakage", "excluded_other"]
class FeatureSchemaError(ValueError): pass

def load_feature_schema(path: Path = DEFAULT_SCHEMA) -> dict[str, Any]:
    from .embedded_deployment_config import enabled
    if enabled() and path == DEFAULT_SCHEMA and not path.is_file():
        from .embedded_deployment_config import CONFIGS
        schema = CONFIGS["feature_schema_v1"]
    else:
        schema=json.loads(path.read_text(encoding="utf-8"))
    if schema.get("schema_version")!="1.0": raise FeatureSchemaError("Feature schema version must be 1.0")
    seen={}
    for role in ROLES:
        if role not in schema or not isinstance(schema[role],list): raise FeatureSchemaError(f"Missing feature role: {role}")
        for name in schema[role]:
            if name in seen: raise FeatureSchemaError(f"Feature {name!r} has multiple roles: {seen[name]}, {role}")
            seen[name]=role
    assert_no_feature_leakage(schema["included_numeric"]+schema["included_categorical"],stage="configured_feature_names")
    return schema

def included_features(schema: dict[str,Any]|None=None)->list[str]:
    schema=schema or load_feature_schema(); return schema["included_numeric"]+schema["included_categorical"]

def select_predictive_features(frame: pd.DataFrame, schema: dict[str,Any]|None=None)->pd.DataFrame:
    schema=schema or load_feature_schema(); required=included_features(schema)
    if missing:=set(required)-set(frame.columns): raise FeatureSchemaError(f"Predictive dataframe lacks required schema features: {sorted(missing)}")
    selected=frame.loc[:,required].copy(); assert_no_feature_leakage(selected.columns,stage="raw_dataframe_predictive_inputs"); return selected

def validate_dataset_columns(frame: pd.DataFrame,name:str,schema:dict[str,Any]|None=None,stage:str="model_ready")->dict[str,Any]:
    schema=schema or load_feature_schema(); roles={col:role for role in ROLES for col in schema[role]}
    unknown=sorted(set(frame.columns)-set(roles)); missing=sorted(set(included_features(schema))-set(frame.columns))
    if stage not in {"pre_feature_engineering", "model_ready"}: raise FeatureSchemaError(f"Unsupported dataset stage: {stage}")
    allowed_missing=set(schema.get("derived_features",[])) if stage=="pre_feature_engineering" else set()
    blocking_missing=sorted(set(missing)-allowed_missing)
    rows=[]
    for col in frame.columns:
        rows.append({"dataset":name,"column":col,"dtype":str(frame[col].dtype),"missing_count":int(frame[col].isna().sum()),"missing_fraction":float(frame[col].isna().mean()),"role":roles.get(col,"unknown"),"reason":schema.get("reasons",{}).get(col,"")})
    return {"dataset":name,"stage":stage,"row_count":len(frame),"column_count":len(frame.columns),"unknown_columns":unknown,"missing_included_features":missing,"blocking_missing_features":blocking_missing,"compatible":not unknown and not blocking_missing,"columns":rows}

def build_schema_report(repo_root:Path=REPO_ROOT)->dict[str,Any]:
    schema=load_feature_schema(); reports=[]
    for name,spec in schema["datasets"].items():
        if isinstance(spec,str): spec={"path":spec,"stage":"model_ready"}
        reports.append(validate_dataset_columns(pd.read_csv(repo_root/spec["path"],low_memory=False),name,schema,spec["stage"]))
    return {"feature_schema_version":schema["feature_schema_version"],"included_features":included_features(schema),"datasets":reports}
