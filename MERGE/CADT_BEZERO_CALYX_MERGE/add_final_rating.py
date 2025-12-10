#!/usr/bin/env python3
# add_final_rating.py
#
# Create a unified Calyx-style final rating column (Tier 1/2/3)
# Priority: use Calyx if present; otherwise map BeZero.
#
# Usage example:
#   python add_final_rating.py \
#     --in projects_enriched.csv \
#     --out projects_enriched_with_final_rating.csv
#
# (Optional explicit columns)
#   --calyx-col calyx_rating --bezero-col bezero_rating

import argparse
import re
import sys
import pandas as pd

# ---------- Helpers ----------
def norm_text(x):
    if pd.isna(x): return ""
    return str(x).strip()

def normalize_calyx_tier(val):
    """Normalize many Calyx formats to 'Tier 1' / 'Tier 2' / 'Tier 3'."""
    s = norm_text(val).upper().replace("-", " ").replace("_", " ")
    # Accept variants like 'TIER1', 'TIER 1', 'Tier 1 (top 15%)', '1'
    m = re.search(r"\bTIER\s*([123])\b", s)
    if m: return f"Tier {m.group(1)}"
    m = re.search(r"\b([123])\b", s)
    if m and ("TIER" in s or len(s) == 1):  # cautious: only lone digits or if TIER mentioned
        return f"Tier {m.group(1)}"
    return None

def normalize_bezero_grade(val):
    """
    Normalize BeZero grades like 'AAA', 'AA', 'A', 'BBB', 'BB', 'B', 'CCC', 'CC', 'D',
    optionally with + or - suffixes. We keep only the leading A/B/C/D run.
    """
    s = norm_text(val).upper()
    # Grab the leading run of letters A-D (e.g., 'BBB', 'AA', 'A', 'CCC', 'D')
    m = re.match(r"\s*([ABCD]{1,3})\b", s)
    if m:
        return m.group(1)
    return None

def bezero_to_tier(grade):
    """Map BeZero letter grades to Calyx-style tiers (per your spec)."""
    if not grade:
        return None
    if grade in {"AAA", "AA", "A"}:
        return "Tier 1"
    if grade in {"BBB", "BB", "B"}:
        return "Tier 2"
    if grade in {"CCC", "CC", "D"}:
        return "Tier 3"
    # Fallbacks: any grade starting with 'C' or 'D' → Tier 3
    if grade.startswith("C") or grade == "D":
        return "Tier 3"
    return None

def guess_column(df, include_terms, prefer_terms=None):
    """
    Heuristic to find a column by keywords.
    include_terms: list[str] that must appear in column name (case-insensitive)
    prefer_terms:  list[str] optional extra hints to sort candidates
    """
    cols = list(df.columns)
    cand = []
    for c in cols:
        name = c.lower()
        if all(term.lower() in name for term in include_terms):
            score = 0
            if prefer_terms:
                score += sum(1 for p in prefer_terms if p.lower() in name)
            # shorter names slightly preferred
            score -= 0.01 * len(name)
            cand.append((score, c))
    if not cand:
        return None
    cand.sort(reverse=True)
    return cand[0][1]

# ---------- Core ----------
def add_final_rating(in_path, out_path, calyx_col=None, bezero_col=None):
    df = pd.read_csv(in_path, low_memory=False)

    # Try to guess column names if not provided
    if not calyx_col or calyx_col not in df.columns:
        # look for "calyx" + ("tier" or "rating")
        calyx_col = guess_column(df, ["calyx", "tier"], prefer_terms=["rating"]) or \
                    guess_column(df, ["calyx", "rating"], prefer_terms=["tier"])
    if not bezero_col or bezero_col not in df.columns:
        # look for "bezero" + ("rating" or "grade")
        bezero_col = guess_column(df, ["bezero", "rating"], prefer_terms=["overall","label","grade"]) or \
                     guess_column(df, ["bezero", "grade"], prefer_terms=["overall","rating","label"]) or \
                     guess_column(df, ["bezero"], prefer_terms=["rating","grade"])

    # If still missing, show helpful error
    missing = []
    if calyx_col is None:
        missing.append("Calyx rating column (e.g., contains 'calyx' and 'tier' or 'rating')")
    if bezero_col is None:
        missing.append("BeZero rating column (e.g., contains 'bezero' and 'rating' or 'grade')")
    if missing:
        print("⚠️ Could not auto-detect some columns:", file=sys.stderr)
        for m in missing:
            print("   - " + m, file=sys.stderr)
        print("\nTip: pass them explicitly, e.g.:", file=sys.stderr)
        print('  --calyx-col calyx_rating  --bezero-col bezero_rating', file=sys.stderr)
        # We still proceed if at least one exists; final_rating will be based on whichever is found.
        # If neither exists, we bail:
        if calyx_col is None and bezero_col is None:
            raise SystemExit("No rating columns found. Re-run with explicit --calyx-col / --bezero-col.")

    # Create normalized helper columns (without altering originals)
    calyx_norm = None
    if calyx_col and calyx_col in df.columns:
        calyx_norm = df[calyx_col].apply(normalize_calyx_tier)

    bezero_norm = None
    if bezero_col and bezero_col in df.columns:
        bezero_grade = df[bezero_col].apply(normalize_bezero_grade)
        bezero_norm = bezero_grade.apply(bezero_to_tier)

    # Compute final rating by your rules
    final = []
    source = []
    for i in range(len(df)):
        calyx_val = calyx_norm.iat[i] if calyx_norm is not None else None
        bezero_val = bezero_norm.iat[i] if bezero_norm is not None else None
        if calyx_val:        # priority to Calyx if present
            final.append(calyx_val)
            source.append("calyx")
        elif bezero_val:     # fallback to mapped BeZero
            final.append(bezero_val)
            source.append("bezero_mapped")
        else:
            final.append(None)
            source.append("none")

    df["final_rating"] = final
    df["final_rating_source"] = source

    # Save
    df.to_csv(out_path, index=False)

    # Small summary
    counts = pd.Series(df["final_rating"]).value_counts(dropna=False).to_dict()
    print("✅ Saved:", out_path)
    print("   Column used for Calyx:", calyx_col)
    print("   Column used for BeZero:", bezero_col)
    print("   final_rating counts:", counts)

# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True, help="Input enriched CSV")
    ap.add_argument("--out", dest="out_path", required=True, help="Output CSV with final_rating")
    ap.add_argument("--calyx-col", dest="calyx_col", default=None, help="Name of Calyx rating column")
    ap.add_argument("--bezero-col", dest="bezero_col", default=None, help="Name of BeZero rating column")
    args = ap.parse_args()

    add_final_rating(
        in_path=args.in_path,
        out_path=args.out_path,
        calyx_col=args.calyx_col,
        bezero_col=args.bezero_col
    )

if __name__ == "__main__":
    main()
