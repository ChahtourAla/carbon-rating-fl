#!/usr/bin/env python3
"""
merge_bezero_calyx_projects.py

Usage example:
  python merge_bezero_calyx_projects.py \
      --bezero bezero_project_details.csv \
      --calyx calyx_projects.csv \
      --out projects_all.csv \
      --matched_out matched_projects.csv \
      --threshold 0.88 \
      --prefer_same_country

Outputs:
  - projects_all.csv         # ALL projects (matched + unmatched) with flags
  - matched_projects.csv     # ONLY matched projects (has_bezero & has_calyx)
  - unmatched_bezero.csv     # Only in BeZero
  - unmatched_calyx.csv      # Only in Calyx
"""

import argparse
import csv
import hashlib
import re
import unicodedata
from difflib import SequenceMatcher
from collections import defaultdict
import pandas as pd

# ---------- simple normalizers ----------

STOPWORDS = {
    "project","programme","program","the","and","of","for","ltd","sa","gmbh",
    "inc","llc","co","company","limited","sarl","srl","pty","bv","ag","kg"
}

ISO2_TO_NAME = {
    "us":"united states","uk":"united kingdom","gb":"united kingdom","ca":"canada",
    "br":"brazil","in":"india","cn":"china","id":"indonesia","mx":"mexico",
    "de":"germany","fr":"france","es":"spain","it":"italy","au":"australia",
    "za":"south africa","ng":"nigeria","ke":"kenya","rw":"rwanda",
    "ar":"argentina","cl":"chile","pe":"peru","co":"colombia",
    "ae":"united arab emirates","sa":"saudi arabia","qa":"qatar",
    "vn":"vietnam","th":"thailand","ph":"philippines","kr":"south korea","jp":"japan"
}

def ascii_fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    s = s.encode("ascii", "ignore").decode("ascii")
    return s.lower().strip()

def normalize_name(name: str) -> str:
    s = ascii_fold(name)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    tokens = [t for t in s.split() if t and t not in STOPWORDS]
    return " ".join(tokens)

def normalize_country(country_value: str) -> str:
    if not isinstance(country_value, str):
        return ""
    s = ascii_fold(country_value).replace(".", "").replace(",", " ").strip()
    if len(s) in (2,3) and s.isalpha():
        if s in ISO2_TO_NAME: return ISO2_TO_NAME[s]
        if s == "usa": return "united states"
    if s in {"us","u s","u.s","u.s."}: return "united states"
    if s in {"u k","u.k","u.k.","gb"}: return "united kingdom"
    return s

def seq_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()

def jaccard(a_tokens: set, b_tokens: set) -> float:
    if not a_tokens or not b_tokens: return 0.0
    inter = len(a_tokens & b_tokens)
    union = len(a_tokens | b_tokens)
    return inter/union if union else 0.0

def make_block_key(name: str) -> str:
    s = re.sub(r"[^a-z0-9]", "", normalize_name(name))
    return s[:7]

def sha1_id(name_norm: str, country_norm: str) -> str:
    return hashlib.sha1(f"{name_norm}|{country_norm}".encode("utf-8")).hexdigest()[:16]

# ---------- core steps ----------

def load_inputs(bezero_path: str, calyx_path: str):
    bezero = pd.read_csv(bezero_path, low_memory=False)
    calyx = pd.read_csv(calyx_path, low_memory=False)
    return bezero, calyx

def standardize_columns(bezero: pd.DataFrame, calyx: pd.DataFrame):
    bz_name = "name" if "name" in bezero.columns else bezero.columns[0]
    bz_country = "countryIso" if "countryIso" in bezero.columns else ("country" if "country" in bezero.columns else None)

    cx_name = "project_name" if "project_name" in calyx.columns else calyx.columns[0]
    cx_country = "country" if "country" in calyx.columns else ("countryIso" if "countryIso" in calyx.columns else None)

    bezero = bezero.copy(); calyx = calyx.copy()
    bezero["project_name_source"] = bezero[bz_name].astype(str)
    calyx["project_name_source"] = calyx[cx_name].astype(str)
    bezero["country_source"] = bezero[bz_country].astype(str) if bz_country else ""
    calyx["country_source"] = calyx[cx_country].astype(str) if cx_country else ""

    bezero["project_name_clean"] = bezero["project_name_source"].apply(normalize_name)
    calyx["project_name_clean"] = calyx["project_name_source"].apply(normalize_name)
    bezero["country_clean"] = bezero["country_source"].apply(normalize_country)
    calyx["country_clean"] = calyx["country_source"].apply(normalize_country)
    return bezero, calyx

def deduplicate_within_source(df: pd.DataFrame, tag: str) -> pd.DataFrame:
    df = df.copy()
    before = len(df)
    df["_dupe_key"] = df["project_name_clean"] + "||" + df["country_clean"]
    df = df.drop_duplicates(subset=["_dupe_key"], keep="first").drop(columns=["_dupe_key"])
    after = len(df)
    print(f"[{tag}] removed {before-after} internal duplicates (kept {after}).")
    return df

def build_blocks(calyx: pd.DataFrame):
    by_block = defaultdict(list)
    by_first_token = defaultdict(list)
    for idx, row in calyx.iterrows():
        by_block[make_block_key(row["project_name_source"])].append(idx)
        tokens = row["project_name_clean"].split()
        if tokens: by_first_token[tokens[0]].append(idx)
    return by_block, by_first_token

def best_match_for_bezero_row(b_row, calyx, by_block, by_first_token,
                              name_threshold=0.88, prefer_same_country=True):
    name_src = b_row["project_name_source"]
    name_clean = b_row["project_name_clean"]
    country_clean = b_row["country_clean"]
    tokens_b = set(name_clean.split())

    candidates = set()
    candidates.update(by_block.get(make_block_key(name_src), []))
    tks = name_clean.split()
    if tks: candidates.update(by_first_token.get(tks[0], []))
    if prefer_same_country and country_clean:
        same_country_idx = calyx.index[calyx["country_clean"] == country_clean].tolist()
        if len(same_country_idx) <= 2000:
            candidates.update(same_country_idx)

    if not candidates:
        return None, 0.0, "no_candidates"

    best_idx, best_score = None, 0.0
    for jdx in candidates:
        c_row = calyx.loc[jdx]
        name_c = c_row["project_name_clean"]
        tokens_c = set(name_c.split())
        sim = seq_similarity(name_clean, name_c)
        jac = jaccard(tokens_b, tokens_c)
        score = 0.7*sim + 0.3*jac
        if country_clean and c_row["country_clean"]:
            if country_clean == c_row["country_clean"]:
                score += 0.05
            elif country_clean in c_row["country_clean"] or c_row["country_clean"] in country_clean:
                score += 0.02
        if score > best_score:
            best_idx, best_score = jdx, score

    if best_score >= name_threshold:
        return best_idx, float(round(best_score, 4)), "block_token_country"
    return None, float(round(best_score, 4)), "below_threshold"

def merge_sources(bezero: pd.DataFrame, calyx: pd.DataFrame,
                  threshold=0.88, prefer_same_country=True):
    by_block, by_first_token = build_blocks(calyx)
    used_cx = set()
    merged_rows = []

    for _, b_row in bezero.iterrows():
        jdx, score, method = best_match_for_bezero_row(
            b_row, calyx, by_block, by_first_token,
            name_threshold=threshold, prefer_same_country=prefer_same_country
        )

        if jdx is not None and jdx not in used_cx:
            c_row = calyx.loc[jdx]
            used_cx.add(jdx)
            name_can = b_row["project_name_source"] or c_row["project_name_source"]
            country_can = b_row["country_source"] or c_row["country_source"]
            canonical_id = sha1_id(b_row["project_name_clean"] or c_row["project_name_clean"],
                                   b_row["country_clean"] or c_row["country_clean"])
            merged = {
                "canonical_project_id": canonical_id,
                "project_name_canonical": name_can,
                "country_canonical": country_can,
                "has_bezero": True,
                "has_calyx": True,
                "match_score": score,
                "match_method": method,
            }
            bezero_pref = {f"bezero_{col}": b_row[col] for col in b_row.index
                           if col not in {"project_name_source","country_source","project_name_clean","country_clean"}}
            calyx_pref = {f"calyx_{col}": c_row[col] for col in c_row.index
                          if col not in {"project_name_source","country_source","project_name_clean","country_clean"}}
            merged.update(bezero_pref); merged.update(calyx_pref)
            merged_rows.append(merged)
        else:
            canonical_id = sha1_id(b_row["project_name_clean"], b_row["country_clean"])
            merged = {
                "canonical_project_id": canonical_id,
                "project_name_canonical": b_row["project_name_source"],
                "country_canonical": b_row["country_source"],
                "has_bezero": True,
                "has_calyx": False,
                "match_score": score,
                "match_method": method,
            }
            bezero_pref = {f"bezero_{col}": b_row[col] for col in b_row.index
                           if col not in {"project_name_source","country_source","project_name_clean","country_clean"}}
            merged.update(bezero_pref)
            merged_rows.append(merged)

    for j in calyx.index:
        if j in used_cx: continue
        c_row = calyx.loc[j]
        canonical_id = sha1_id(c_row["project_name_clean"], c_row["country_clean"])
        merged = {
            "canonical_project_id": canonical_id,
            "project_name_canonical": c_row["project_name_source"],
            "country_canonical": c_row["country_source"],
            "has_bezero": False,
            "has_calyx": True,
            "match_score": 0.0,
            "match_method": "only_calyx",
        }
        calyx_pref = {f"calyx_{col}": c_row[col] for col in c_row.index
                      if col not in {"project_name_source","country_source","project_name_clean","country_clean"}}
        merged.update(calyx_pref)
        merged_rows.append(merged)

    merged_df = pd.DataFrame(merged_rows)

    # Order columns
    canon_cols = ["canonical_project_id","project_name_canonical","country_canonical",
                  "has_bezero","has_calyx","match_score","match_method"]
    bz_cols = sorted([c for c in merged_df.columns if c.startswith("bezero_")])
    cx_cols = sorted([c for c in merged_df.columns if c.startswith("calyx_")])
    merged_df = merged_df.reindex(columns=canon_cols + bz_cols + cx_cols)

    unmatched_bezero = merged_df[(merged_df["has_bezero"]) & (~merged_df["has_calyx"])].copy()
    unmatched_calyx  = merged_df[(merged_df["has_calyx"]) & (~merged_df["has_bezero"])].copy()
    matched_only     = merged_df[(merged_df["has_bezero"]) & (merged_df["has_calyx"])].copy()

    return merged_df, matched_only, unmatched_bezero, unmatched_calyx

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bezero", required=True, help="BeZero CSV path")
    ap.add_argument("--calyx", required=True, help="Calyx CSV path")
    ap.add_argument("--out", default="projects_all.csv", help="Master output CSV (ALL projects)")
    ap.add_argument("--matched_out", default="matched_projects.csv", help="Matched-only output CSV")
    ap.add_argument("--threshold", type=float, default=0.88, help="Match acceptance threshold (0..1)")
    ap.add_argument("--prefer_same_country", action="store_true", help="Bias toward same-country candidates")
    args = ap.parse_args()

    bezero, calyx = load_inputs(args.bezero, args.calyx)
    bezero, calyx = standardize_columns(bezero, calyx)
    bezero = deduplicate_within_source(bezero, "BeZero")
    calyx  = deduplicate_within_source(calyx,  "Calyx")

    merged_df, matched_only, unmatched_bezero, unmatched_calyx = merge_sources(
        bezero, calyx, threshold=args.threshold, prefer_same_country=args.prefer_same_country
    )

    merged_df.to_csv(args.out, index=False, quoting=csv.QUOTE_MINIMAL)
    matched_only.to_csv(args.matched_out, index=False, quoting=csv.QUOTE_MINIMAL)
    unmatched_bezero.to_csv("unmatched_bezero.csv", index=False)
    unmatched_calyx.to_csv("unmatched_calyx.csv", index=False)

    print(f"✅ ALL projects   → {args.out} (rows: {len(merged_df)})")
    print(f"✅ MATCHED only   → {args.matched_out} (rows: {len(matched_only)})")
    print(f"🟠 BeZero-only    → unmatched_bezero.csv (rows: {len(unmatched_bezero)})")
    print(f"🔵 Calyx-only     → unmatched_calyx.csv (rows: {len(unmatched_calyx)})")
    print("Tip: Lower --threshold (e.g., 0.86) for more matches; raise (e.g., 0.90) for stricter.")
    
if __name__ == "__main__":
    main()
