#!/usr/bin/env python3
# make_matched_projects_with_ratings.py
# Create ONE CSV that contains ONLY matched CADT projects, keeping all CADT columns
# and appending ALL ratings columns at the end (no audits, no extra outputs).

import argparse
import re
import unicodedata
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

# ---------------- Normalization helpers ----------------

COUNTRY_MAP = {
    "us": "united states", "u.s.": "united states", "u.s": "united states",
    "usa": "united states", "u s a": "united states",
    "united states of america": "united states",
    "uk": "united kingdom", "u.k.": "united kingdom",
    "great britain": "united kingdom", "gb": "united kingdom",
    "cote divoire": "ivory coast", "côte divoire": "ivory coast",
    "cote d ivoire": "ivory coast", "côte d ivoire": "ivory coast",
    "democratic republic of the congo": "congo (democratic republic)",
    "drc": "congo (democratic republic)",
    "lao pdr": "laos", "lao peoples democratic republic": "laos",
    "viet nam": "vietnam",
    "korea republic of": "south korea", "republic of korea": "south korea", "korea south": "south korea",
    "russian federation": "russia",
    "united republic of tanzania": "tanzania",
    "bolivia (plurinational state of)": "bolivia",
    "brasil": "brazil",
}

COMMON_TOKENS = {
    "project", "program", "initiative", "carbon", "offset", "credits", "credit",
    "reforestation", "forest", "energy"
}

def fold_accents(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c))

def norm_text(x: object) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip().lower()
    s = fold_accents(s)
    s = s.replace("&", " and ")
    s = re.sub(r"[\(\)\[\]\{\}\.,;:\/\\\|]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def norm_country(x: object) -> str:
    s = norm_text(x)
    return COUNTRY_MAP.get(s, s)

def norm_name(x: object) -> str:
    s = norm_text(x)
    toks = [t for t in s.split() if t not in COMMON_TOKENS]
    return " ".join(toks)

def norm_registry(x: object) -> str:
    s = norm_text(x)
    s = s.replace("verra vcs", "verra").replace("vcs", "verra")
    s = s.replace("gold standard registry", "gold standard").replace("goldstandard", "gold standard")
    return s

def norm_id(x: object) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip().upper()
    s = re.sub(r"[^A-Z0-9]+", "", s)
    return s

def extract_code_any(text: object) -> str:
    """Find a code like VCS1234, GS5678, CDM123456 in arbitrary text/URL; else URL tail; else ''."""
    if pd.isna(text):
        return ""
    s = str(text)
    m = re.findall(r"\b((?:VCS|GS|CDM)\s*[-_ ]?\s*\d{2,})\b", s, flags=re.I)
    if m:
        first = m[0]
        first = re.sub(r"\s+", "", first)
        first = first.replace("-", "").replace("_", "")
        return first.upper()
    if s.startswith("http"):
        return norm_text(s.rstrip("/").split("/")[-1])
    return ""

def uniq_join(series, delim=" | "):
    vals = [str(x).strip() for x in series if str(x).strip() != ""]
    seen = set(); out = []
    for v in vals:
        if v not in seen:
            seen.add(v); out.append(v)
    return delim.join(out)

# ---------------- Utilities ----------------

def autodetect(cols: List[str], candidates: List[str]) -> str:
    s = set(cols)
    for c in candidates:
        if c in s:
            return c
    norm_map = {re.sub(r"[^a-z0-9]+", "", c.lower()): c for c in cols}
    for c in candidates:
        key = re.sub(r"[^a-z0-9]+", "", c.lower())
        if key in norm_map:
            return norm_map[key]
    return ""

def exact_join(left, right, keys_left, keys_right, label):
    """Return df of ['__rid__','warehouseprojectid','match_method'] for exact normalized joins."""
    if any(k == "" for k in keys_left) or any(k == "" for k in keys_right):
        return pd.DataFrame(columns=["__rid__", "warehouseprojectid", "match_method"])
    l = left[["warehouseprojectid"] + keys_left].drop_duplicates()
    r = right[["__rid__"] + keys_right].drop_duplicates()
    m = l.merge(r, left_on=keys_left, right_on=keys_right, how="inner")
    if m.empty:
        return pd.DataFrame(columns=["__rid__", "warehouseprojectid", "match_method"])
    m["match_method"] = label
    return m[["__rid__", "warehouseprojectid", "match_method"]]

# ---------------- Main ----------------

def main():
    p = argparse.ArgumentParser(description="Generate ONE CSV with ONLY matched CADT projects + ratings columns appended.")
    p.add_argument("--cadt", required=True, help="Path to CADT CSV (all-columns-per-project).")
    p.add_argument("--ratings", required=True, help="Path to ratings CSV.")
    p.add_argument("--out", default="cadt_matched_with_ratings_only.csv", help="Output CSV path (matched projects only).")
    args = p.parse_args()

    cadt = pd.read_csv(args.cadt, dtype=str).fillna("")
    ratings = pd.read_csv(args.ratings, dtype=str).fillna("")

    if "warehouseprojectid" not in cadt.columns:
        raise SystemExit("CADT CSV must contain 'warehouseprojectid'.")

    # Stable id per ratings row
    ratings = ratings.reset_index(drop=True).copy()
    ratings["__rid__"] = range(len(ratings))

    # Detect key fields
    cadt_name = "projectname" if "projectname" in cadt.columns else autodetect(cadt.columns.tolist(), ["project_name","name","title"])
    cadt_country = "country" if "country" in cadt.columns else autodetect(cadt.columns.tolist(), ["host_country"])
    cadt_reg = "currentregistry" if "currentregistry" in cadt.columns else ""
    cadt_pid = "projectid" if "projectid" in cadt.columns else ""
    cadt_opid = "originprojectid" if "originprojectid" in cadt.columns else ""
    cadt_link = "projectlink" if "projectlink" in cadt.columns else ""

    rc = ratings.columns.tolist()
    r_wpid = autodetect(rc, ["warehouseprojectid","warehouse_project_id"])
    r_pname = autodetect(rc, ["projectname","project_name","name","project_title","project"])
    r_country = autodetect(rc, ["country","host_country"])
    r_creg = autodetect(rc, ["currentregistry","registry","current_registry","registry_name"])
    r_pid  = autodetect(rc, ["projectid","project_id","registry_project_id","verra_id","gs_id"])
    r_oreg = autodetect(rc, ["registryoforigin","originregistry","original_registry"])
    r_opid = autodetect(rc, ["originprojectid","origin_project_id"])
    r_link = autodetect(rc, ["projectlink","url","project_url","link"])

    # Derived normalized columns
    cadt["_name_norm"] = cadt[cadt_name].map(norm_name) if cadt_name else ""
    ratings["_name_norm"] = ratings[r_pname].map(norm_name) if r_pname else ""

    cadt["_country_norm"] = cadt[cadt_country].map(norm_country) if cadt_country else ""
    ratings["_country_norm"] = ratings[r_country].map(norm_country) if r_country else ""

    cadt["_reg_norm"] = cadt[cadt_reg].map(norm_registry) if cadt_reg else ""
    ratings["_reg_norm"] = ratings[r_creg].map(norm_registry) if r_creg else ""

    cadt["_pid_norm"] = cadt[cadt_pid].map(norm_id) if cadt_pid else ""
    ratings["_pid_norm"] = ratings[r_pid].map(norm_id) if r_pid else ""

    if "registryoforigin" in cadt.columns:
        cadt["_oreg_norm"] = cadt["registryoforigin"].map(norm_registry)
    else:
        cadt["_oreg_norm"] = ""
    ratings["_oreg_norm"] = ratings[r_oreg].map(norm_registry) if r_oreg else ""

    cadt["_opid_norm"] = cadt[cadt_opid].map(norm_id) if cadt_opid else ""
    ratings["_opid_norm"] = ratings[r_opid].map(norm_id) if r_opid else ""

    cadt["_slug"] = cadt[cadt_link].map(extract_code_any) if cadt_link else ""
    ratings["_slug"] = ratings[r_link].map(extract_code_any) if r_link else ""

    # Deep scan ratings for ANY embedded codes (IDs in any text col)
    text_cols = [c for c in ratings.columns if ratings[c].dtype == object and c not in {"__rid__"}]
    ratings["_any_code"] = ""
    for c in text_cols:
        tmp = ratings[c].map(extract_code_any)
        ratings["_any_code"] = np.where((ratings["_any_code"] == "") & (tmp != ""), tmp, ratings["_any_code"])

    # Matching passes (priority order, exact only)
    matches = []

    # 1) warehouseprojectid
    if r_wpid:
        tmp = exact_join(cadt, ratings.rename(columns={r_wpid: "_wpid"}), ["warehouseprojectid"], ["_wpid"], "wpid")
        matches.append(tmp)

    # 2) (currentregistry, projectid)
    if cadt_reg and cadt_pid and r_creg and r_pid:
        tmp = exact_join(cadt, ratings, ["_reg_norm", "_pid_norm"], ["_reg_norm", "_pid_norm"], "registry+projid")
        matches.append(tmp)

    # 3) (registryoforigin, originprojectid)
    if cadt_opid and r_opid and r_oreg:
        tmp = exact_join(cadt, ratings, ["_oreg_norm", "_opid_norm"], ["_oreg_norm", "_opid_norm"], "originregistry+originid")
        matches.append(tmp)

    # 4) URL slug/ID
    if cadt_link and r_link:
        tmp = exact_join(cadt, ratings, ["_slug"], ["_slug"], "url_slug")
        matches.append(tmp)

    # 5) any extracted code -> projectid / originprojectid
    if cadt_pid and "_any_code" in ratings.columns:
        tmp = exact_join(cadt, ratings, ["_pid_norm"], ["_any_code"], "anycode->projid")
        matches.append(tmp)
    if cadt_opid and "_any_code" in ratings.columns:
        tmp = exact_join(cadt, ratings, ["_opid_norm"], ["_any_code"], "anycode->originid")
        matches.append(tmp)

    # 6) (projectname, country) exact after normalization
    if cadt_name and cadt_country and r_pname and r_country:
        tmp = exact_join(cadt, ratings, ["_name_norm", "_country_norm"], ["_name_norm", "_country_norm"], "name+country")
        matches.append(tmp)

    matches = [m for m in matches if m is not None and not m.empty]
    combined = pd.concat(matches, ignore_index=True) if matches else pd.DataFrame(columns=["__rid__", "warehouseprojectid", "match_method"])

    # Deduplicate by rating row (keep first = strongest pass)
    final_matched = combined.drop_duplicates(subset=["__rid__"], keep="first")

    # Build ratings payload per project (append ALL ratings columns except helpers)
    ratings_payload_cols = [c for c in ratings.columns if c not in {"__rid__"} and not c.startswith("_")]
    if not final_matched.empty:
        matched_payload = final_matched.merge(ratings[["__rid__"] + ratings_payload_cols], on="__rid__", how="left")
        per_project = (matched_payload
                       .groupby("warehouseprojectid")
                       .agg(**{col: (col, uniq_join) for col in ratings_payload_cols})
                       .reset_index())
    else:
        per_project = pd.DataFrame(columns=["warehouseprojectid"] + ratings_payload_cols)

    # Filter CADT to matched projects only
    matched_ids = set(per_project["warehouseprojectid"])
    cadt_matched = cadt[cadt["warehouseprojectid"].isin(matched_ids)].copy()

    # Append ratings columns at the end (avoid name collisions)
    def append_ratings(cadt_df, payload_df):
        if payload_df.empty:
            return cadt_df.copy()
        collision = [c for c in payload_df.columns if c in cadt_df.columns and c != "warehouseprojectid"]
        ren = {c: f"ratings__{c}" for c in collision}
        payload_df = payload_df.rename(columns=ren)
        merged = cadt_df.merge(payload_df, on="warehouseprojectid", how="left")
        base_cols = list(cadt_df.columns)
        extra_cols = [c for c in merged.columns if c not in base_cols]
        return merged[base_cols + extra_cols]

    matched_with_ratings = append_ratings(cadt_matched, per_project)

    # Write ONLY the matched file
    out_path = Path(args.out)
    matched_with_ratings.to_csv(out_path, index=False)

    # Console summary
    print({
        "cadt_projects_total": int(cadt.shape[0]),
        "ratings_rows_total": int(ratings.shape[0]),
        "matched_rating_rows": int(final_matched['__rid__'].nunique()),
        "matched_projects": int(len(matched_ids)),
        "output_csv": str(out_path)
    })

if __name__ == "__main__":
    main()
