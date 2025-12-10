#!/usr/bin/env python3
# consolidate_all_columns_by_project.py
# Reads a CADT-style Excel workbook (many sheets / many tables per sheet),
# normalizes columns, merges EVERYTHING, and outputs ONE row per project
# (key = warehouseprojectid) that includes **ALL columns from ALL tables**.
#
# For columns that have multiple values per project, values are concatenated
# as unique, order-preserving strings (default delimiter = " | ").
#
# Usage:
#   pip install pandas openpyxl
#   python consolidate_all_columns_by_project.py projects-data-cadt.xlsx -o all_columns_per_project.csv
#
# Notes:
# - We do NOT drop "identical-by-content" columns anymore to keep *all* columns.
# - Duplicate-named columns are still merged (first non-null wins).
# - If a column holds dates, we coerce to datetime and join unique ISO dates.

import argparse
import re
from pathlib import Path
from typing import List, Optional, Dict, Any

import numpy as np
import pandas as pd


# =============== Helpers ===============

def norm_col(s: Any) -> str:
    """Normalize raw headers to snake_case and harmonize common names."""
    s = str(s or "").strip()
    # Drop Excel placeholder headers like "Unnamed: 3"
    s = re.sub(r"^unnamed:?\s*\d+\s*$", "", s, flags=re.I)
    s = s.rstrip(":")
    s = re.sub(r"[\n\t]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    s = s.lower()
    # Common harmonization
    s = s.replace("project id", "project_id")
    s = s.replace("project name", "project_name")
    s = s.replace("in-country", "in_country")
    s = s.replace("geo id", "geo_id")
    # Non-alphanumeric -> underscore
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def split_blocks(df: pd.DataFrame) -> List[pd.DataFrame]:
    """Split a headerless sheet into rectangular table blocks separated by blank rows."""
    empty = df.isna().all(axis=1)
    blocks, start = [], None
    for i, is_empty in enumerate(list(empty) + [True]):  # sentinel to flush last block
        if not is_empty and start is None:
            start = i
        elif is_empty and start is not None:
            block = df.iloc[start:i].copy()
            block = block.dropna(axis=1, how="all")
            if block.shape[0] >= 2 and block.shape[1] >= 2:
                blocks.append(block)
            start = None
    return blocks


def block_to_table(block: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Pick first reasonably dense row as header and return tidy table."""
    header_row_idx = None
    for idx in block.index:
        if block.loc[idx].notna().sum() >= 2:
            header_row_idx = idx
            break
    if header_row_idx is None:
        return None
    header = block.loc[header_row_idx]
    data = block.loc[header_row_idx + 1 :].dropna(how="all")
    try:
        data.columns = header.values
    except Exception:
        data.columns = [f"col_{i}" for i in range(data.shape[1])]
    data = data.loc[:, ~data.isna().all()]
    return data if (data.shape[0] and data.shape[1] >= 2) else None


def combine_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Merge duplicate-named columns by taking the first non-null across duplicates."""
    out, seen = {}, set()
    for c in df.columns:
        if c in seen:
            continue
        duplicate_names = [x for x in df.columns if x == c]
        if len(duplicate_names) == 1:
            out[c] = df[c]
        else:
            out[c] = df[duplicate_names].bfill(axis=1).iloc[:, 0]
        seen.add(c)
    return pd.DataFrame(out)


def to_dt(series: pd.Series) -> pd.Series:
    """Coerce to datetime and strip tz if present."""
    s = pd.to_datetime(series, errors="coerce")
    try:
        s = s.dt.tz_localize(None)
    except Exception:
        pass
    return s


def first_present(cols: List[str], candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in cols:
            return c
    return None


# =============== Ingestion ===============

def read_all_tables(xlsx_path: str) -> pd.DataFrame:
    """
    Read every sheet and every table block, normalize headers, and return one tall DataFrame.
    We intentionally DO NOT drop identical-content columns now (keep ALL columns).
    """
    xls = pd.ExcelFile(xlsx_path)
    tables: List[pd.DataFrame] = []

    for sheet in xls.sheet_names:
        try:
            raw = pd.read_excel(xlsx_path, sheet_name=sheet, header=None, dtype=object)
        except Exception:
            continue

        raw = raw.dropna(how="all").dropna(axis=1, how="all")
        if raw.empty:
            continue

        # If it's one contiguous table (no blank rows)
        if raw.isna().all(axis=1).sum() == 0:
            header = raw.iloc[0].values
            data = raw.iloc[1:].copy()
            data.columns = header
            data = data.dropna(how="all")
            if data.shape[0] and data.shape[1] >= 2:
                tables.append(data)
        else:
            for block in split_blocks(raw):
                tbl = block_to_table(block)
                if tbl is not None:
                    tables.append(tbl)

    # Fallback if nothing parsed
    if not tables:
        for sheet in xls.sheet_names:
            try:
                df = pd.read_excel(xlsx_path, sheet_name=sheet, header=0, dtype=object)
                df = df.dropna(how="all").dropna(axis=1, how="all")
                if df.shape[0] and df.shape[1] >= 2:
                    tables.append(df)
            except Exception:
                pass

    if not tables:
        raise RuntimeError("No tables detected in the Excel file.")

    full = pd.concat(tables, ignore_index=True, sort=False)

    # Normalize columns and tidy
    full.columns = [norm_col(c) for c in full.columns]
    full = combine_duplicate_columns(full)
    # Keep ALL columns now; only drop completely empty rows
    full = full.dropna(how="all").drop_duplicates(keep="first").reset_index(drop=True)

    # Try to coerce likely date columns (so they'll stringify consistently when joined)
    for c in full.columns:
        if any(tok in c for tok in ["date", "start", "end"]) and full[c].notna().any():
            full[c] = to_dt(full[c])

    return full


# =============== Aggregation to one row per project ===============

def uniq_join(series: pd.Series, delim: str = " | ") -> Optional[str]:
    """
    Join unique values in order of first appearance.
    - Datetime: format as YYYY-MM-DD (if time component is midnight) else ISO.
    - Others: cast to string, strip, and join.
    Returns None if no non-null values.
    """
    if series.dtype.kind in ("M",):  # datetime64
        vals = series.dropna().astype("datetime64[ns]")
        if vals.empty:
            return None
        # Decide formatting per value
        out = []
        for dtv in vals:
            # pandas Timestamp
            ts = pd.to_datetime(dtv, errors="coerce")
            if pd.isna(ts):
                continue
            # If time is midnight or NaT, show date only
            if ts.hour == 0 and ts.minute == 0 and ts.second == 0 and ts.microsecond == 0:
                out.append(ts.strftime("%Y-%m-%d"))
            else:
                out.append(ts.isoformat(timespec="seconds"))
        # unique, preserve order
        seen = set()
        ordered = []
        for v in out:
            if v not in seen:
                seen.add(v)
                ordered.append(v)
        return delim.join(ordered) if ordered else None

    # general path: strings/numbers/objects
    vals = series.dropna().astype(str).map(lambda x: x.strip())
    if vals.empty:
        return None
    seen = set()
    ordered = []
    for v in vals:
        if v == "":
            continue
        if v not in seen:
            seen.add(v)
            ordered.append(v)
    return delim.join(ordered) if ordered else None


def consolidate_all_columns(xlsx_path: str,
                            out_csv: str,
                            key: str = "warehouseprojectid",
                            delim: str = " | ") -> pd.DataFrame:
    """
    Build a single wide table with ALL columns from ALL tables, aggregated to one row per `key`.
    - Every non-key column is aggregated with unique, order-preserving concatenation.
    - Adds a `records_per_project` column (how many raw rows were merged into each project).
    - Keeps columns like in_country_region, geographical_identifier, field, field_id, verificationbody, etc.
    """
    df = read_all_tables(xlsx_path)

    if key not in df.columns:
        raise RuntimeError(
            f"Unique key column '{key}' not found after normalization. "
            f"Available columns include: {', '.join(list(df.columns)[:30])} ..."
        )

    # Ensure key is string-like to avoid groupby surprises with mixed types
    df[key] = df[key].astype(str)

    # Keep original column order (minus key first)
    other_cols = [c for c in df.columns if c != key]

    # Prepare aggregation dict: all non-key columns -> uniq_join
    agg_dict: Dict[str, Any] = {c: (c, lambda s, _delim=delim: uniq_join(s, _delim)) for c in other_cols}

    # Group and aggregate
    grouped = df.groupby(key, dropna=False).agg(**agg_dict)

    # After .agg with NamedAgg, columns keep original names
    result = grouped.reset_index()

    # How many raw rows per project we collapsed
    counts = df.groupby(key, dropna=False).size().rename("records_per_project").reset_index()
    result = result.merge(counts, on=key, how="left")

    # Sort by key for stable output
    result = result.sort_values(by=[key], kind="mergesort").reset_index(drop=True)

    # Save
    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)

    print(f"✅ Consolidated table saved: {out} | rows={result.shape[0]}, cols={result.shape[1]}")
    return result


# =============== CLI ===============

def main():
    parser = argparse.ArgumentParser(
        description="Consolidate ALL columns from a CADT Excel workbook into ONE row per project (key = warehouseprojectid)."
    )
    parser.add_argument("input", help="Path to CADT Excel file (.xlsx)")
    parser.add_argument("-o", "--out", default=None, help="Output CSV path (default: <input>-all-columns-per-project.csv)")
    parser.add_argument("--key", default="warehouseprojectid", help="Unique project key column name (default: warehouseprojectid)")
    parser.add_argument("--delim", default=" | ", help="Delimiter for joining multiple values (default: ' | ')")
    args = parser.parse_args()

    inp = Path(args.input)
    if not inp.exists():
        raise SystemExit(f"Input file not found: {inp}")

    out = Path(args.out) if args.out else inp.with_name(inp.stem + "-all-columns-per-project.csv")
    consolidate_all_columns(str(inp), str(out), key=args.key, delim=args.delim)


if __name__ == "__main__":
    main()
