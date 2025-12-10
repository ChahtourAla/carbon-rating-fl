#!/usr/bin/env python3
import argparse, re, unicodedata, time
from difflib import SequenceMatcher
from collections import defaultdict
import numpy as np, pandas as pd

# ---------------- Norm helpers ----------------
def ascii_fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    return s.encode("ascii", "ignore").decode("ascii").strip().lower()

STOPWORDS = {"project","programme","program","the","and","of","for","ltd","sa","gmbh",
             "inc","llc","co","company","limited","sarl","srl","pty","bv","ag","kg"}

def normalize_name(name: str) -> str:
    s = ascii_fold(str(name))
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    toks = [t for t in s.split() if t and t not in STOPWORDS]
    return " ".join(toks)

def normalize_country(country: str) -> str:
    if not isinstance(country, str): return ""
    s = ascii_fold(country).replace(".", "").replace(",", " ").strip()
    if s in {"us","u s","u.s","u.s.","usa"}: return "united states"
    if s in {"uk","u k","u.k","u.k.","gb"}:  return "united kingdom"
    return s

def normalize_registry(reg: str) -> str:
    if not isinstance(reg, str): return ""
    s = ascii_fold(reg)
    if "verra" in s or "vcs" in s:                         return "vcs"
    if "gold" in s or s == "gs":                           return "gs"
    if "cdm" in s or "unfccc" in s:                        return "cdm"
    if "american carbon registry" in s or "acr" in s:      return "acr"
    if "climate action reserve" in s or re.fullmatch(r"car", s): return "car"
    if "puro" in s:                                        return "puro"
    return re.sub(r"[^a-z0-9]", "", s)

def normalize_project_code(pid: str) -> str:
    if not isinstance(pid, str): return ""
    s = ascii_fold(pid)
    s = re.sub(r"[^a-z0-9]", "", s)
    s = re.sub(r"^(vcu|vcs|gs|cdm)+", "", s)
    return s

def seq_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()

def jaccard_tokens(a: str, b: str) -> float:
    A = set(a.split()); B = set(b.split())
    if not A or not B: return 0.0
    return len(A & B) / len(A | B)

# ---------------- CADT collapse (fast) ----------------
CADT_ID_COL     = "warehouseprojectid"
CADT_REG_COLS   = ["registryoforigin", "currentregistry"]
CADT_PROJ_COLS  = ["originprojectid", "projectid"]
CADT_NAME_COL   = "projectname"
CADT_CNTRY_COL  = "geographycountry"

# Keep only useful CADT columns (big perf win)
CADT_WHITELIST = [
    # identity / traceability
    "warehouseprojectid","registryoforigin","currentregistry","originprojectid","projectid",
    "program","projectlink","projectdeveloper",
    # naming & geo
    "projectname","geographycountry","geographystate","geographyregion","geographyaddress",
    "latitude","longitude",
    # method / sector
    "sectoralscope","projecttype","methodology","methodologyversion","methodologicalapproach","projecttags",
    # dates / vintages
    "creditingperiodstart","creditingperiodend","vintagestart","vintageend",
    # verification & status
    "validationbody","validationdate","verificationbody","verificationreportdate","verificationapproach",
    "projectstatus","projectstatusdate",
    # issuance / units
    "unitcount","unitquantity","issuancebody","issuancelink",
    # labels / cobenefits
    "cobenefit","label","labeltype","labellink",
]

def collapse_cadt_fast(df: pd.DataFrame, verbose: bool=False) -> pd.DataFrame:
    d = df.copy().reset_index(drop=True)

    # Trim to whitelist (keep existing among them)
    keep = [c for c in CADT_WHITELIST if c in d.columns]
    if not keep:
        # If columns are differently cased, fallback to all (but still fast path)
        keep = list(d.columns)
    d = d[keep].copy()

    # Ensure key helpers present
    for col in (CADT_NAME_COL, CADT_CNTRY_COL):
        if col not in d.columns: d[col] = np.nan

    # Build normalized registry/id
    reg_raw = pd.Series(np.nan, index=d.index)
    for c in CADT_REG_COLS:
        if c in d.columns:
            reg_raw = reg_raw.fillna(d[c])
    pid_raw = pd.Series(np.nan, index=d.index)
    for c in CADT_PROJ_COLS:
        if c in d.columns:
            pid_raw = pid_raw.fillna(d[c])

    d["cadt_registry_norm"]   = reg_raw.apply(normalize_registry)
    d["cadt_project_id_norm"] = pid_raw.apply(normalize_project_code)

    # Join key: prefer warehouseprojectid if unique, else reg+id
    if CADT_ID_COL in d.columns and d[CADT_ID_COL].notna().sum() > 0:
        d["cadt_join_key"] = d[CADT_ID_COL].astype(str)
        if d["cadt_join_key"].nunique() == len(d):
            # Looks already 1 row per project → no collapse needed
            out = d.copy()
            if verbose: print("CADT collapse: warehouseprojectid unique → skip grouping")
        else:
            if verbose: print("CADT collapse: grouping by warehouseprojectid (fast first/sum)")
            nums = [c for c in ("unitcount","unitquantity") if c in d.columns]
            d_sorted = d.sort_index()  # stable first
            first = d_sorted.groupby("cadt_join_key", as_index=False).first()
            if nums:
                sums = d.groupby("cadt_join_key")[nums].sum().reset_index()
                out = first.drop(columns=nums, errors="ignore").merge(sums, on="cadt_join_key", how="left")
            else:
                out = first
    else:
        key = (d["cadt_registry_norm"].fillna("") + "::" + d["cadt_project_id_norm"].fillna(""))
        key = key.replace("::", np.nan)
        d["cadt_join_key"] = key
        if verbose: print("CADT collapse: grouping by registry_norm+project_id_norm (fast first/sum)")
        nums = [c for c in ("unitcount","unitquantity") if c in d.columns]
        d_sorted = d.sort_index()
        first = d_sorted.groupby("cadt_join_key", dropna=True, as_index=False).first()
        if nums:
            sums = d.groupby("cadt_join_key")[nums].sum().reset_index()
            out = first.drop(columns=nums, errors="ignore").merge(sums, on="cadt_join_key", how="left")
        else:
            out = first

    # Prefix non-helper columns with cadt_
    rename_map = {}
    for c in out.columns:
        if c.startswith("cadt_") or c == "cadt_join_key":
            continue
        rename_map[c] = f"cadt_{c}"
    out = out.rename(columns=rename_map).reset_index(drop=True)

    # Clean fields used for matching
    out["cadt_name_clean"]    = out.get("cadt_projectname", pd.Series(index=out.index, dtype="object")).apply(normalize_name)
    out["cadt_country_clean"] = out.get("cadt_geographycountry", pd.Series(index=out.index, dtype="object")).apply(normalize_country)

    return out

# ---------------- Prepare merged ----------------
def extract_id_keys_from_merged(row: pd.Series) -> set:
    keys = set()

    reg = row.get("calyx_registry", "")
    pid = row.get("calyx_registry_project_id", "")
    reg_norm = normalize_registry(str(reg))
    pid_norm = normalize_project_code(str(pid))
    if reg_norm and pid_norm: keys.add((reg_norm, pid_norm))

    bzr = str(row.get("bezero_registry_id", "") or "")
    if bzr:
        m = re.match(r"([a-zA-Z]+)[\s\-_:]*([a-zA-Z0-9]+)", bzr.strip())
        if m:
            reg2 = normalize_registry(m.group(1)); pid2 = normalize_project_code(m.group(2))
            if reg2 and pid2: keys.add((reg2, pid2))
        reg2 = normalize_registry(bzr); pid2 = normalize_project_code(bzr)
        if reg2 and pid2: keys.add((reg2, pid2))
    return keys

def prepare_merged(merged: pd.DataFrame):
    m = merged.copy().reset_index(drop=True)
    if "project_name_canonical" not in m.columns:
        if "bezero_name" in m.columns:
            m["project_name_canonical"] = m["bezero_name"]
        elif "calyx_project_name" in m.columns:
            m["project_name_canonical"] = m["calyx_project_name"]
        else:
            m["project_name_canonical"] = ""
    if "country_canonical" not in m.columns:
        m["country_canonical"] = m.get("bezero_countryIso", m.get("calyx_country",""))

    m["merged_name_clean"]    = m["project_name_canonical"].astype(str).apply(normalize_name)
    m["merged_country_clean"] = m["country_canonical"].astype(str).apply(normalize_country)

    # Build ID map
    id_map = defaultdict(list)
    for idx, row in m.iterrows():
        for k in extract_id_keys_from_merged(row):
            id_map[k].append(int(idx))

    # Country & first-token blocking
    by_country = defaultdict(list)
    by_first   = defaultdict(list)
    for idx, row in m.iterrows():
        c = row["merged_country_clean"]
        if c: by_country[c].append(int(idx))
        tks = row["merged_name_clean"].split()
        if tks: by_first[tks[0]].append(int(idx))

    return m, id_map, by_country, by_first

# ---------------- Matching ----------------
def best_name_match_for_cadt_row(c_row, merged, by_country, by_first,
                                 name_threshold=0.90, require_same_country=True, max_fallback=False):
    name_c = c_row["cadt_name_clean"]
    country_c = c_row["cadt_country_clean"]

    # If CADT row has neither country nor any token, skip to avoid all-to-all explosion
    if not country_c and not name_c.split():
        return None, 0.0, "no_country_no_tokens"

    candidates = set()
    if require_same_country and country_c:
        candidates.update(by_country.get(country_c, []))
        if not candidates:
            # No merged projects in that country → bail quickly
            return None, 0.0, "no_country_candidates"
    else:
        tks = name_c.split()
        if tks:
            candidates.update(by_first.get(tks[0], []))
        if not candidates:
            # Avoid all-to-all fallback (slow); mark unmatched
            return None, 0.0, "no_block_candidates"

    best_idx, best_score, method = None, 0.0, "no_candidates"
    for idx in candidates:
        m_row = merged.iloc[int(idx)]
        name_m = m_row["merged_name_clean"]
        sim = seq_similarity(name_c, name_m)
        jac = jaccard_tokens(name_c, name_m)
        score = 0.7*sim + 0.3*jac
        if require_same_country and country_c and m_row["merged_country_clean"]:
            if country_c == m_row["merged_country_clean"]:
                score += 0.05
        if score > best_score:
            best_idx, best_score = int(idx), score
            method = "name_country" if require_same_country else "name_block"

    if best_score >= name_threshold:
        return best_idx, round(float(best_score), 4), method
    return None, round(float(best_score), 4), "below_threshold"

def match_cadt_to_merged(cadt, merged, id_map, by_country, by_first,
                         name_threshold=0.90, require_same_country=True, verbose=False, sample=None):
    used_merged = set()
    matches = []
    unmatched_cadt = set()

    total = len(cadt) if not sample else min(sample, len(cadt))
    t0 = time.time()
    for n, (c_idx, c_row) in enumerate(cadt.iloc[:total].iterrows(), 1):
        # 1) ID match
        key = (c_row.get("cadt_registry_norm",""), c_row.get("cadt_project_id_norm",""))
        cand = id_map.get(key, []) if key[0] and key[1] else []
        if cand:
            m_idx = next((i for i in cand if i not in used_merged), None)
            if m_idx is not None:
                matches.append({"merged_idx": int(m_idx), "cadt_idx": int(c_idx),
                                "method": "id_match", "score": 1.0})
                used_merged.add(int(m_idx))
            else:
                unmatched_cadt.add(int(c_idx))
        else:
            # 2) Name+country
            m_idx, score, method = best_name_match_for_cadt_row(
                c_row, merged, by_country, by_first,
                name_threshold=name_threshold, require_same_country=require_same_country
            )
            if m_idx is not None and m_idx not in used_merged:
                matches.append({"merged_idx": int(m_idx), "cadt_idx": int(c_idx),
                                "method": method, "score": score})
                used_merged.add(int(m_idx))
            else:
                unmatched_cadt.add(int(c_idx))

        if verbose and n % 1000 == 0:
            dt = time.time() - t0
            print(f"[progress] CADT {n}/{total} rows processed in {dt:.1f}s, "
                  f"matches={len(matches)}, unmatched={len(unmatched_cadt)}")

    if verbose:
        dt = time.time() - t0
        print(f"[done] processed {total} CADT rows in {dt:.1f}s. "
              f"matches={len(matches)}, unmatched={len(unmatched_cadt)}")
    return matches, unmatched_cadt

# ---------------- Enrich & save ----------------
def enrich_with_cadt(merged_path, cadt_path, out_path, report_path,
                     name_threshold=0.90, require_same_country=True, verbose=False, sample=None):
    if verbose: print("[load] reading CSVs…")
    merged = pd.read_csv(merged_path, low_memory=False).reset_index(drop=True)
    raw_cadt = pd.read_csv(cadt_path, low_memory=False).reset_index(drop=True)
    if verbose: print(f"[load] merged rows={len(merged)}, cadt rows={len(raw_cadt)}")

    if verbose: print("[collapse] preparing CADT…")
    cadt = collapse_cadt_fast(raw_cadt, verbose=verbose)
    if verbose: print(f"[collapse] CADT collapsed rows={len(cadt)}")

    if verbose: print("[prep] preparing merged blocking maps…")
    merged_prep, id_map, by_country, by_first = prepare_merged(merged)
    if verbose:
        print(f"[prep] merged countries={len(by_country)}, first-token buckets={len(by_first)}, id_keys={len(id_map)}")

    if verbose: print("[match] matching CADT → merged…")
    matches, unmatched_cadt_idx = match_cadt_to_merged(
        cadt, merged_prep, id_map, by_country, by_first,
        name_threshold=name_threshold, require_same_country=require_same_country,
        verbose=verbose, sample=sample
    )

    match_df = pd.DataFrame(matches)

    # Report (safe iloc use)
    if not match_df.empty:
        rep = (match_df
               .assign(
                   cadt_join_key        = cadt.iloc[match_df["cadt_idx"].values]["cadt_join_key"].values,
                   cadt_registry_norm   = cadt.iloc[match_df["cadt_idx"].values]["cadt_registry_norm"].values,
                   cadt_project_id_norm = cadt.iloc[match_df["cadt_idx"].values]["cadt_project_id_norm"].values,
                   cadt_name            = cadt.iloc[match_df["cadt_idx"].values]["cadt_projectname"].values
                                          if "cadt_projectname" in cadt.columns else "",
                   cadt_country         = cadt.iloc[match_df["cadt_idx"].values]["cadt_geographycountry"].values
                                          if "cadt_geographycountry" in cadt.columns else "",
                   merged_canonical_project_id = merged_prep.iloc[match_df["merged_idx"].values]["canonical_project_id"].values,
                   merged_name          = merged_prep.iloc[match_df["merged_idx"].values]["project_name_canonical"].values,
                   merged_country       = merged_prep.iloc[match_df["merged_idx"].values]["country_canonical"].values
               )
              )[["merged_idx","cadt_idx",
                 "merged_canonical_project_id","cadt_join_key",
                 "method","score",
                 "cadt_registry_norm","cadt_project_id_norm",
                 "cadt_name","cadt_country","merged_name","merged_country"]]
    else:
        rep = pd.DataFrame(columns=["merged_idx","cadt_idx","merged_canonical_project_id","cadt_join_key",
                                    "method","score","cadt_registry_norm","cadt_project_id_norm",
                                    "cadt_name","cadt_country","merged_name","merged_country"])

    enriched = merged.copy()
    if not match_df.empty:
        cadt_cols_to_add = [c for c in cadt.columns if c != "cadt_join_key"]
        cadt_subset = cadt.iloc[match_df["cadt_idx"].values][["cadt_join_key"] + cadt_cols_to_add].copy()
        cadt_subset["__merge_row_id__"] = match_df["merged_idx"].values
        cadt_subset = cadt_subset.set_index("__merge_row_id__")
        for col in cadt_cols_to_add:
            enriched.loc[cadt_subset.index, col] = cadt_subset[col].values

    if verbose: print("[save] writing outputs…")
    enriched.to_csv(out_path, index=False)
    rep.to_csv(report_path, index=False)
    cadt.iloc[list(unmatched_cadt_idx)].to_csv("unmatched_cadt.csv", index=False)

    matched_merged_idx = set(match_df["merged_idx"].tolist()) if not match_df.empty else set()
    merged.iloc[[i for i in range(len(merged)) if i not in matched_merged_idx]].to_csv("merged_without_cadt.csv", index=False)

    if verbose:
        print(f"✅ Enriched → {out_path}  (rows: {len(enriched)})")
        print(f"📄 Report   → {report_path} (rows: {len(rep)})")
        print(f"🟠 CADT unmatched → unmatched_cadt.csv (rows: {len(unmatched_cadt_idx)})")
        print(f"🔵 Master w/o CADT → merged_without_cadt.csv (rows: {len(merged)-len(matched_merged_idx)})")

# ---------------- CLI ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--cadt", required=True)
    ap.add_argument("--out", default="projects_enriched.csv")
    ap.add_argument("--report", default="cadt_match_report.csv")
    ap.add_argument("--name_threshold", type=float, default=0.90)
    ap.add_argument("--require_same_country", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--sample", type=int, default=None, help="Match only first N CADT rows (debug/perf test)")
    args = ap.parse_args()

    enrich_with_cadt(
        merged_path=args.merged,
        cadt_path=args.cadt,
        out_path=args.out,
        report_path=args.report,
        name_threshold=args.name_threshold,
        require_same_country=args.require_same_country,
        verbose=args.verbose,
        sample=args.sample
    )

if __name__ == "__main__":
    main()
