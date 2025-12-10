#!/usr/bin/env python3
# clean_dataset_for_modeling.py
#
# Cleans a merged/enriched carbon projects dataset for ML:
#  - Drops rows without ratings (no final_rating; and no Calyx/BeZero fallback).
#  - Drops bad columns: very sparse (<=10 non-nulls OR <5% filled) or constant.
#  - Builds features-only and modeling datasets (with target final_rating).
#  - Excludes leakage columns (rating/tier/grade), pure identifiers/links, and
#    matching helper columns from the feature set.
#
# Usage (PowerShell one line):
#   python .\clean_dataset_for_modeling.py `
#     --in "projects_enriched_with_bz_percentiles.csv" `
#     --out-clean "projects_clean.csv" `
#     --out-features "projects_features_only.csv" `
#     --out-model "projects_modeling_dataset.csv"
#
# Optional knobs:
#   --final-col final_rating
#   --calyx-col calyx_ghg_rating
#   --bz-tier-col bz_tier_percentile
#   --bz-grade-col bezero_rating_headline
#   --min-nonnull 10
#   --min-fill-pct 5.0

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ------------------ small helpers ------------------
def norm_text(x):
    if pd.isna(x): return ""
    return str(x).strip()

def normalize_calyx_tier(val):
    s = norm_text(val).upper().replace("-", " ").replace("_", " ")
    m = re.search(r"\bTIER\s*([123])\b", s)
    if m: return f"Tier {m.group(1)}"
    if s in {"TIER 1","TIER 2","TIER 3"}: return s.title()
    return None

def detect_dtype(s: pd.Series):
    # quick guess for reporting only
    try:
        pd.to_numeric(s.dropna().head(100), errors="raise")
        return "numeric"
    except Exception:
        pass
    try:
        pd.to_datetime(s.dropna().head(100), errors="raise")
        return "datetime"
    except Exception:
        pass
    return "text"

ID_TOKENS       = ["id","uid","guid","uuid","hash","slug","url","link","href"]
LEAK_TOKENS     = ["rating","tier","grade","final_rating","finalrating","bz_tier_percentile",
                   "final_rating_source","final_rating_rule"]
# Helper tokens (avoid generic "score" so we don't drop real quality scores)
HELPER_TOKENS   = ["match", "similarity", "threshold"]

def looks_like_id(name: str) -> bool:
    n = name.lower()
    return any(tok in n for tok in ID_TOKENS)

def looks_like_leakage(name: str) -> bool:
    n = name.lower()
    return any(tok in n for tok in LEAK_TOKENS)

def looks_like_helper(name: str) -> bool:
    n = name.lower()
    return any(tok in n for tok in HELPER_TOKENS)

def pct(x, denom):
    return 100.0 * x / max(1, denom)


# ------------------ core cleaning ------------------
def clean_dataset(
    in_path: str,
    out_clean: str,
    out_features: str,
    out_model: str,
    final_col: str = "final_rating",
    calyx_col: str | None = None,
    bz_tier_col: str | None = None,
    bz_grade_col: str | None = None,
    min_nonnull: int = 10,
    min_fill_pct: float = 5.0,
    out_audit: str | None = "column_audit.csv",
    out_drop_report: str | None = "columns_to_drop.csv",
    out_nonfeature_report: str | None = "non_feature_columns.csv",
):
    df = pd.read_csv(in_path, low_memory=False)
    n0 = len(df)

    # ---------- determine rows that "have a rating" ----------
    # Preferred: final_rating present
    has_final = df[final_col].notna() if final_col in df.columns else pd.Series([False]*n0, index=df.index)

    # Fallback signals if final not present: Calyx tier or BeZero tier/grade
    has_calyx = pd.Series([False]*n0, index=df.index)
    if calyx_col and calyx_col in df.columns:
        has_calyx = df[calyx_col].apply(lambda v: normalize_calyx_tier(v) is not None)

    has_bz = pd.Series([False]*n0, index=df.index)
    if bz_tier_col and bz_tier_col in df.columns:
        # accept "Tier 1/2/3" or '1/2/3'
        def ok_bz_tier(v):
            s = norm_text(v)
            if not s: return False
            if re.search(r"\bTIER\s*[123]\b", s.upper()): return True
            return s in {"1","2","3"}
        has_bz = df[bz_tier_col].apply(ok_bz_tier)
    elif bz_grade_col and bz_grade_col in df.columns:
        has_bz = df[bz_grade_col].notna()

    has_any_rating = has_final | has_calyx | has_bz
    df = df.loc[has_any_rating].copy()
    n_after_rows = len(df)

    # ---------- audit columns on the filtered rows ----------
    audit_rows = []
    for c in df.columns:
        s = df[c]
        nn = int(s.notna().sum())
        uniq = int(s.dropna().nunique())
        is_const = (len(s.dropna().unique()) == 1)
        audit_rows.append({
            "column": c,
            "dtype_guess": detect_dtype(s),
            "non_null": nn,
            "non_null_pct": round(pct(nn, n_after_rows), 1),
            "unique_non_null": uniq,
            "constant_non_null": is_const,
            "looks_like_id": looks_like_id(c),
            "looks_like_leakage": looks_like_leakage(c),
            "looks_like_helper": looks_like_helper(c),
        })
    audit = pd.DataFrame(audit_rows)

    # ---------- choose columns to drop (bad structure only) ----------
    to_drop = []
    for _, row in audit.iterrows():
        c = row["column"]
        reason = None
        if row["non_null"] <= min_nonnull or row["non_null_pct"] < min_fill_pct:
            reason = "sparse_column"
        if reason is None and row["constant_non_null"] and row["non_null"] > 0:
            reason = "constant_value"
        if reason:
            to_drop.append((c, reason))

    drop_df = pd.DataFrame(to_drop, columns=["column","reason"]).sort_values("reason")
    drop_set = set(drop_df["column"].tolist())

    # Build "do not use as features" list (but keep them in the clean file for traceability)
    non_feature = set()
    non_feature.update([c for c in audit.loc[audit["looks_like_leakage"], "column"].tolist()])  # all rating/tier/grade
    non_feature.update([c for c in audit.loc[audit["looks_like_id"], "column"].tolist()])       # IDs/links
    non_feature.update([c for c in audit.loc[audit["looks_like_helper"], "column"].tolist()])   # match helpers

    # ---------- produce outputs ----------
    # 1) Clean dataset (bad columns removed; rows without rating already removed)
    df_clean = df.drop(columns=[c for c in drop_set if c in df.columns])

    # 2) Features-only = clean minus non-feature columns
    feature_cols = [c for c in df_clean.columns if c not in non_feature]
    # never use the target as a feature
    if final_col in feature_cols:
        feature_cols.remove(final_col)
    df_features = df_clean[feature_cols].copy()

    # 3) Modeling dataset = features + final_col (if present)
    if final_col in df_clean.columns:
        df_model = df_features.copy()
        df_model[final_col] = df_clean[final_col]
    else:
        df_model = df_features.copy()  # no target found

    # save
    Path(out_clean).parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(out_clean, index=False)
    df_features.to_csv(out_features, index=False)
    df_model.to_csv(out_model, index=False)

    if out_audit:
        audit.sort_values(["looks_like_leakage","non_null_pct","unique_non_null"],
                          ascending=[False, True, True]).to_csv(out_audit, index=False)
    if out_drop_report:
        drop_df.to_csv(out_drop_report, index=False)
    if out_nonfeature_report:
        pd.DataFrame({"column": sorted(non_feature)}).to_csv(out_nonfeature_report, index=False)

    # summary
    print("✅ Cleaning complete")
    print(f"   Rows (input):         {n0}")
    print(f"   Rows (kept w/ rating):{n_after_rows}")
    print(f"   Dropped columns:      {len(drop_set)} (sparse/constant)")
    print(f"   Non-feature columns:  {len(non_feature)} (leakage/IDs/helpers)")
    print("   Wrote:")
    print(f"     - Clean dataset:         {out_clean}")
    print(f"     - Features-only:         {out_features}")
    print(f"     - Modeling dataset:      {out_model}")
    if out_audit: print(f"     - Column audit:          {out_audit}")
    if out_drop_report: print(f"     - Columns to drop:       {out_drop_report}")
    if out_nonfeature_report: print(f"     - Non-feature columns:   {out_nonfeature_report}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True)
    ap.add_argument("--out-clean", dest="out_clean", required=True)
    ap.add_argument("--out-features", dest="out_features", required=True)
    ap.add_argument("--out-model", dest="out_model", required=True)
    ap.add_argument("--final-col", dest="final_col", default="final_rating")
    ap.add_argument("--calyx-col", dest="calyx_col", default="calyx_ghg_rating")
    ap.add_argument("--bz-tier-col", dest="bz_tier_col", default="bz_tier_percentile")
    ap.add_argument("--bz-grade-col", dest="bz_grade_col", default="bezero_rating_headline")
    ap.add_argument("--min-nonnull", type=int, default=10)
    ap.add_argument("--min-fill-pct", type=float, default=5.0)
    ap.add_argument("--audit", dest="out_audit", default="column_audit.csv")
    ap.add_argument("--drop-report", dest="out_drop_report", default="columns_to_drop.csv")
    ap.add_argument("--nonfeature-report", dest="out_nonfeature_report", default="non_feature_columns.csv")
    args = ap.parse_args()

    clean_dataset(
        in_path=args.in_path,
        out_clean=args.out_clean,
        out_features=args.out_features,
        out_model=args.out_model,
        final_col=args.final_col,
        calyx_col=args.calyx_col,
        bz_tier_col=args.bz_tier_col,
        bz_grade_col=args.bz_grade_col,
        min_nonnull=args.min_nonnull,
        min_fill_pct=args.min_fill_pct,
        out_audit=args.out_audit,
        out_drop_report=args.out_drop_report,
        out_nonfeature_report=args.out_nonfeature_report,
    )

if __name__ == "__main__":
    main()
