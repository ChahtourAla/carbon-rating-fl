#!/usr/bin/env python3
# bz_percentile_tiers_fused.py
#
# 1) Create BeZero percentile tiers (if needed)
# 2) Fuse Calyx tier and BeZero percentile tier into a single final_rating:
#      - If {Tier1, Tier3} -> Tier2 (middle)
#      - If {Tier1, Tier2} or {Tier2, Tier3} -> pessimistic (higher number)
#      - If equal -> keep it
#      - If one missing -> use the one present
#      - Else -> None
#
# Usage (letters AAA..D):
#   python .\bz_percentile_tiers_fused.py `
#     --in "projects_enriched.csv" `
#     --out "projects_enriched_with_bz_percentiles.csv" `
#     --calyx-col calyx_ghg_rating `
#     --bezero-grade-col bezero_rating_headline `
#     --tier1-pct 0.15 `
#     --tier3-pct 0.25
#
# If you already have BeZero tiers in a column (e.g., bz_tier_percentile), pass:
#   --bezero-tiers-col bz_tier_percentile
#
# If you have a numeric BeZero score column instead of letters:
#   --bezero-score-col bezero_overall_score

import argparse, math, re, sys
import pandas as pd
import numpy as np

# ---------- helpers ----------
def norm_text(x):
    if pd.isna(x): return ""
    return str(x).strip()

def normalize_calyx_tier(val):
    s = norm_text(val).upper().replace("-", " ").replace("_", " ")
    if not s: return None
    m = re.search(r"\bTIER\s*([123])\b", s)
    if m: return f"Tier {m.group(1)}"
    if s in {"TIER 1","TIER 2","TIER 3"}:
        return s.title()
    return None

# Map BeZero letter grades to ordinal (higher is better)
BZ_GRADE_ORDER = {
    "D": 0, "C": 1, "CC": 2, "CCC": 3,
    "B": 4, "BB": 5, "BBB": 6,
    "A": 7, "AA": 8, "AAA": 9,
}

def normalize_bz_grade_to_score(val):
    s = norm_text(val).upper()
    m = re.match(r"\s*([ABCD]{1,3})", s)
    if not m: return None
    g = m.group(1)
    return BZ_GRADE_ORDER.get(g)

def choose_column(df, required_keywords, prefer_keywords=()):
    cands = []
    for c in df.columns:
        name = c.lower()
        if all(k.lower() in name for k in required_keywords):
            score = sum(1 for p in prefer_keywords if p.lower() in name) - 0.01*len(name)
            cands.append((score, c))
    if not cands:
        return None
    cands.sort(reverse=True)
    return cands[0][1]

def assign_percentile_tiers(scores: pd.Series, tier1_pct=0.15, tier3_pct=0.25, tie_policy="extend"):
    """
    scores: higher is better. Returns 'Tier 1'/'Tier 2'/'Tier 3'/None.
    """
    out = pd.Series([None]*len(scores), index=scores.index, dtype=object)
    valid = scores.dropna()
    if valid.empty:
        return out

    order = valid.sort_values(ascending=False, kind="mergesort")
    n = len(order)

    t1_count = math.ceil(n * float(tier1_pct))
    t3_count = math.ceil(n * float(tier3_pct))

    def extend_up_to(idx):
        if idx >= n: return n
        score_cut = order.iloc[idx-1] if idx > 0 else order.iloc[0]
        j = idx
        while j < n and order.iloc[j] == score_cut:
            j += 1
        return j

    def extend_down_from(idx):
        if idx <= 0: return 0
        score_cut = order.iloc[idx]
        j = idx
        while j-1 >= 0 and order.iloc[j-1] == score_cut:
            j -= 1
        return j

    if tie_policy == "extend":
        t1_end = extend_up_to(min(t1_count, n))
        t3_start_nominal = max(n - t3_count, 0)
        t3_start = extend_down_from(t3_start_nominal)
    else:
        t1_end = min(t1_count, n)
        t3_start = max(n - t3_count, 0)

    t1_idx = order.index[:t1_end]
    t3_idx = order.index[t3_start:]
    t2_idx = order.index[t1_end:t3_start]

    out.loc[t1_idx] = "Tier 1"
    out.loc[t2_idx] = "Tier 2"
    out.loc[t3_idx] = "Tier 3"
    return out

def parse_tier_to_int(val):
    s = norm_text(val).upper().replace("-", " ").replace("_", " ")
    if not s: return None
    m = re.search(r"\bTIER\s*([123])\b", s)
    if m: return int(m.group(1))
    if s in {"1","2","3"}: return int(s)
    return None

def int_to_tier(val):
    return f"Tier {val}" if val in (1,2,3) else None

def fuse_tiers(calyx_tier, bz_tier):
    """
    Combine according to your rule:
      - If {1,3} -> 2 (middle)
      - If {1,2} or {2,3} -> pessimistic (max)
      - If equal -> same
      - If one missing -> the one present
      - Else -> None
    Returns (final_tier_label, rule_string)
    """
    c = parse_tier_to_int(calyx_tier)
    b = parse_tier_to_int(bz_tier)

    if c and b:
        if c == b:
            return int_to_tier(c), "agree"
        s = {c, b}
        if s == {1, 3}:
            return "Tier 2", "median_1_3"
        # adjacent pair -> pessimistic (max)
        if s == {1, 2} or s == {2, 3}:
            return int_to_tier(max(c, b)), "pessimistic_adjacent"
        # fallback pessimistic
        return int_to_tier(max(c, b)), "pessimistic"
    elif c:
        return int_to_tier(c), "calyx_only"
    elif b:
        return int_to_tier(b), "bezero_only"
    else:
        return None, "none"

# ---------- main ----------
def run(in_path, out_path,
        calyx_col=None,
        bezero_tiers_col=None,
        bezero_grade_col=None,
        bezero_score_col=None,
        tier1_pct=0.15, tier3_pct=0.25):

    df = pd.read_csv(in_path, low_memory=False)

    # Detect columns if not provided
    if not calyx_col or calyx_col not in df.columns:
        calyx_col = choose_column(df, ["calyx","tier"], prefer_keywords=("rating","ghg")) \
                 or choose_column(df, ["calyx","rating"]) \
                 or calyx_col

    # Prepare BeZero tier column
    if bezero_tiers_col and bezero_tiers_col in df.columns:
        bz_tier = df[bezero_tiers_col].map(lambda x: f"Tier {x}" if str(x).strip() in {"1","2","3"} else str(x)).apply(lambda s: normalize_calyx_tier(s))
    else:
        # Build from score or grade
        if bezero_score_col and bezero_score_col in df.columns:
            bz_score = pd.to_numeric(df[bezero_score_col], errors="coerce")
        else:
            if (not bezero_grade_col) or (bezero_grade_col not in df.columns):
                bezero_grade_col = choose_column(df, ["bezero","rating"], prefer_keywords=("headline","label","overall")) \
                                or choose_column(df, ["bezero","grade"]) \
                                or bezero_grade_col
            bz_score = df[bezero_grade_col].apply(normalize_bz_grade_to_score) if bezero_grade_col and bezero_grade_col in df.columns else None

        if bz_score is not None:
            bz_tier = assign_percentile_tiers(bz_score, tier1_pct=tier1_pct, tier3_pct=tier3_pct, tie_policy="extend")
        else:
            bz_tier = pd.Series([None]*len(df), index=df.index, dtype=object)

    # Normalize Calyx
    calyx_tier = df[calyx_col].apply(normalize_calyx_tier) if calyx_col and calyx_col in df.columns else pd.Series([None]*len(df), index=df.index, dtype=object)

    # Fuse
    finals = []
    rules  = []
    for c, b in zip(calyx_tier, bz_tier):
        fr, rule = fuse_tiers(c, b)
        finals.append(fr)
        rules.append(rule)

    df["bz_tier_percentile"] = bz_tier
    df["final_rating"] = finals
    df["final_rating_rule"] = rules

    df.to_csv(out_path, index=False)

    # Quick summary
    print("✅ Saved:", out_path)
    print("   Calyx col:", calyx_col)
    print("   BeZero tiers col (input):", bezero_tiers_col)
    print("   BeZero grade col:", bezero_grade_col)
    print("   BeZero score col:", bezero_score_col)
    print(f"   Cuts used: Tier1={tier1_pct*100:.1f}%, Tier3={tier3_pct*100:.1f}% (rest Tier2)")
    print("   final_rating counts:\n", pd.Series(df["final_rating"]).value_counts(dropna=False).to_string())
    print("   final_rating_rule:\n", pd.Series(df["final_rating_rule"]).value_counts(dropna=False).to_string())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True, help="Input CSV (merged/enriched)")
    ap.add_argument("--out", dest="out_path", required=True, help="Output CSV")
    ap.add_argument("--calyx-col", dest="calyx_col", default=None, help="Calyx tier column (e.g., calyx_ghg_rating)")
    ap.add_argument("--bezero-tiers-col", dest="bezero_tiers_col", default=None, help="If you already computed BeZero tiers (e.g., bz_tier_percentile)")
    ap.add_argument("--bezero-grade-col", dest="bezero_grade_col", default=None, help="BeZero letter grade column (e.g., bezero_rating_headline)")
    ap.add_argument("--bezero-score-col", dest="bezero_score_col", default=None, help="Numeric BeZero score column (optional)")
    ap.add_argument("--tier1-pct", type=float, default=0.15, help="Top percentile for Tier 1 (default 0.15)")
    ap.add_argument("--tier3-pct", type=float, default=0.25, help="Bottom percentile for Tier 3 (default 0.25)")
    args = ap.parse_args()

    run(
        in_path=args.in_path,
        out_path=args.out_path,
        calyx_col=args.calyx_col,
        bezero_tiers_col=args.bezero_tiers_col,
        bezero_grade_col=args.bezero_grade_col,
        bezero_score_col=args.bezero_score_col,
        tier1_pct=args.tier1_pct,
        tier3_pct=args.tier3_pct
    )

if __name__ == "__main__":
    main()
