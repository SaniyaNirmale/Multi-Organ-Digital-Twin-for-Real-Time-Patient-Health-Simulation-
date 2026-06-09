"""
preprocess_nhanes.py
====================
NHANES 2017–2018 Multi-Organ Biomarker Dataset Preprocessing Pipeline.

Source files (NHANES Cycle J — 2017–2018):
    BIOPRO_J.XPT  → Standard Biochemistry Profile  (ALT, AST, Creatinine)
    DEMO_J.XPT    → Demographic Variables           (Age, Sex)
    GHB_J.XPT     → Glycohemoglobin                (HbA1c)
    GLU_J.XPT     → Plasma Fasting Glucose          (Glucose)
    HSCRP_J.XPT   → High-sensitivity C-reactive Protein (CRP)

NHANES Variable Notes (Cycle J, 2017–2018):
    LBXSATSI  → ALT, Alanine Aminotransferase     (U/L)
    LBXSASSI  → AST, Aspartate Aminotransferase   (U/L)
    LBXSCR    → Serum Creatinine                  (mg/dL)
    LBXGH     → Glycohemoglobin (HbA1c)           (%)
    LBXGLU    → Fasting Plasma Glucose             (mg/dL)
    LBXHSCRP  → High-sensitivity CRP              (mg/L)

    Note: NHANES Cycle J biochemistry file (BIOPRO_J) uses 'LBXSATSI'
    and 'LBXSASSI' for ALT and AST respectively (SI-unit versions).
    These are renamed to 'LBXALT' and 'LBXAST' in the output for
    cross-compatibility with clinical analysis conventions.

Output:
    nhanes_2017_2018_multi_organ_clean.csv

Usage:
    python preprocess_nhanes.py

Dependencies:
    pandas, numpy  (no ML libraries required)
"""

from __future__ import annotations

import os
import sys
import warnings

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=pd.errors.DtypeWarning)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

# Directory containing the raw XPT files (relative to this script's location)
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Datsets")

# Output CSV path
OUTPUT_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "nhanes_2017_2018_multi_organ_clean.csv",
)

# XPT source files → {filename: [columns to extract from this file]}
# Uses the actual NHANES Cycle J variable names found in each file.
XPT_SOURCES: dict[str, list[str]] = {
    "DEMO_J.xpt":   ["SEQN", "RIDAGEYR", "RIAGENDR"],
    # BIOPRO_J: ALT = LBXSATSI, AST = LBXSASSI (SI-unit names in Cycle J)
    "BIOPRO_J.xpt": ["SEQN", "LBXSATSI", "LBXSASSI", "LBXSCR"],
    "GHB_J.xpt":    ["SEQN", "LBXGH"],
    "GLU_J.xpt":    ["SEQN", "LBXGLU"],
    "HSCRP_J.xpt":  ["SEQN", "LBXHSCRP"],
}

# Rename map: raw NHANES names → standardised output column names
RENAME_MAP: dict[str, str] = {
    "LBXSATSI": "LBXALT",   # ALT (U/L)
    "LBXSASSI": "LBXAST",   # AST (U/L)
    # All other required columns already have standard names; no rename needed
}

# Final output column order (after renaming)
REQUIRED_COLUMNS: list[str] = [
    "SEQN", "RIDAGEYR", "RIAGENDR",
    "LBXALT", "LBXAST", "LBXSCR",
    "LBXGH", "LBXGLU", "LBXHSCRP",
]

# Biomarker columns (all lab values; excludes identifiers and demographics)
BIOMARKER_COLUMNS: list[str] = [
    "LBXALT", "LBXAST", "LBXSCR",
    "LBXGH", "LBXGLU", "LBXHSCRP",
]

# Human-readable labels for reporting
COLUMN_LABELS: dict[str, str] = {
    "LBXALT":   "ALT (U/L)",
    "LBXAST":   "AST (U/L)",
    "LBXSCR":   "Serum Creatinine (mg/dL)",
    "LBXGH":    "HbA1c (%)",
    "LBXGLU":   "Fasting Glucose (mg/dL)",
    "LBXHSCRP": "hs-CRP (mg/L)",
}

# Minimum adult age (inclusive) — CKD-EPI and most reference ranges require ≥ 18
MIN_AGE: int = 18


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Load XPT files and extract required columns
# ─────────────────────────────────────────────────────────────────────────────

def load_xpt(filename: str, required_cols: list[str]) -> pd.DataFrame:
    """
    Load a single NHANES XPT file and return only the required columns.

    Parameters
    ----------
    filename : str
        Filename (not full path) of the XPT file inside DATA_DIR.
    required_cols : list[str]
        Columns to retain from this file (must include 'SEQN').

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    FileNotFoundError
        If the XPT file does not exist in DATA_DIR.
    KeyError
        If any required column is absent from the loaded dataframe.
    """
    filepath = os.path.join(DATA_DIR, filename)

    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"XPT file not found: {filepath}\n"
            f"Ensure all five NHANES files are placed in: {DATA_DIR}"
        )

    print(f"  Loading {filename} ...", end=" ")
    df = pd.read_sas(filepath, format="xport", encoding="utf-8")

    # Validate that all required columns exist in the loaded file
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise KeyError(
            f"Expected columns {missing_cols} not found in {filename}.\n"
            f"Available columns: {list(df.columns)}"
        )

    df = df[required_cols].copy()
    print(f"{len(df):,} rows loaded, {len(required_cols)} columns retained.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Merge all datasets on SEQN via sequential inner joins
# ─────────────────────────────────────────────────────────────────────────────

def merge_datasets(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """
    Sequentially inner-join a list of DataFrames on the 'SEQN' key.

    Using inner join ensures only participants present in ALL source files
    are retained, preserving data integrity across organs.

    Parameters
    ----------
    frames : list[pd.DataFrame]
        List of DataFrames each containing a 'SEQN' column.

    Returns
    -------
    pd.DataFrame
        Merged DataFrame with SEQN as the join key.
    """
    merged = frames[0]
    for df in frames[1:]:
        merged = merged.merge(df, on="SEQN", how="inner")
    print(f"  Merged dataset: {len(merged):,} rows × {len(merged.columns)} columns.")
    return merged


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Clean and validate the merged dataset
# ─────────────────────────────────────────────────────────────────────────────

def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the full cleaning pipeline to the merged NHANES dataset.

    Pipeline steps (in order):
        1. Rename raw NHANES variable names to standardised output names.
        2. Keep only the required output columns.
        3. Remove duplicate SEQN entries.
        4. Coerce all biomarker columns to numeric (errors → NaN).
        5. Drop rows with any missing value in required columns.
        6. Remove biologically impossible values (any biomarker ≤ 0).
        7. Filter to adults only (Age ≥ MIN_AGE).
        8. Reset index.

    Parameters
    ----------
    df : pd.DataFrame
        Raw merged DataFrame.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame ready for downstream analysis.
    """
    print(f"\n  Starting rows : {len(df):,}")

    # 3.1 — Rename raw variable names to standardised output column names
    df = df.rename(columns=RENAME_MAP)

    # 3.2 — Keep only the final required columns (in specified order)
    df = df[REQUIRED_COLUMNS].copy()

    # 3.3 — Remove duplicate SEQN values (keep first occurrence)
    n_before = len(df)
    df = df.drop_duplicates(subset="SEQN", keep="first")
    n_dupes = n_before - len(df)
    if n_dupes > 0:
        print(f"  Removed {n_dupes:,} duplicate SEQN rows.")

    # 3.4 — Coerce all biomarker and demographic columns to numeric
    # NHANES XPT files may encode missing values as special float codes or strings.
    for col in BIOMARKER_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["RIDAGEYR"] = pd.to_numeric(df["RIDAGEYR"], errors="coerce")
    df["RIAGENDR"] = pd.to_numeric(df["RIAGENDR"], errors="coerce")

    # 3.5 — Drop rows with missing values in any required column
    n_before = len(df)
    df = df.dropna(subset=REQUIRED_COLUMNS)
    print(f"  Dropped {n_before - len(df):,} rows with missing values.")

    # 3.6 — Remove biologically impossible values (any lab value ≤ 0)
    # All biomarkers are ratio-scale measurements; zero or negative values are
    # physiologically impossible and indicate data errors or encoding artifacts.
    n_before = len(df)
    impossible_mask = (df[BIOMARKER_COLUMNS] <= 0).any(axis=1)
    df = df[~impossible_mask]
    print(f"  Dropped {n_before - len(df):,} rows with non-positive biomarker values.")

    # 3.7 — Filter to adults only (Age ≥ MIN_AGE)
    # CKD-EPI 2009 and most clinical reference ranges apply to adults only.
    n_before = len(df)
    df = df[df["RIDAGEYR"] >= MIN_AGE]
    print(f"  Dropped {n_before - len(df):,} participants below age {MIN_AGE}.")

    # 3.8 — Reset index to a clean 0-based integer sequence
    df = df.reset_index(drop=True)

    print(f"  Final rows     : {len(df):,}")
    return df

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Descriptive statistics and reporting
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(df: pd.DataFrame) -> None:
    """
    Print a structured summary report to stdout.

    Includes:
        - Total row count and sex distribution
        - Mean, SD, Min, Max for each biomarker
        - Pearson correlation matrix across biomarkers
    """
    sep = "═" * 70

    # ── Row count ────────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  DATASET SUMMARY")
    print(sep)
    print(f"  Total participants (rows) : {len(df):,}")

    # ── Sex distribution ─────────────────────────────────────────────────────
    # NHANES RIAGENDR coding: 1 = Male, 2 = Female
    sex_counts = df["RIAGENDR"].value_counts().sort_index()
    males   = int(sex_counts.get(1.0, 0))
    females = int(sex_counts.get(2.0, 0))
    print(f"  Males   (RIAGENDR = 1)    : {males:,}")
    print(f"  Females (RIAGENDR = 2)    : {females:,}")

    # ── Mean ± SD per biomarker ───────────────────────────────────────────────
    print(f"\n{sep}")
    print("  BIOMARKER STATISTICS  (Mean ± SD, Min, Max)")
    print(sep)
    print(f"  {'Biomarker':<32} {'Mean':>10}  {'Std Dev':>10}  {'Min':>10}  {'Max':>10}")
    print(f"  {'-'*32}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*8}")

    for col in BIOMARKER_COLUMNS:
        label = COLUMN_LABELS.get(col, col)
        mean  = df[col].mean()
        std   = df[col].std()
        vmin  = df[col].min()
        vmax  = df[col].max()
        print(f"  {label:<32} {mean:>10.3f}  {std:>10.3f}  {vmin:>10.3f}  {vmax:>10.3f}")

    # ── Pearson correlation matrix ────────────────────────────────────────────
    print(f"\n{sep}")
    print("  BIOMARKER PEARSON CORRELATION MATRIX")
    print(sep)

    corr = df[BIOMARKER_COLUMNS].corr(method="pearson").round(3)

    # Use shortened column labels for the matrix header
    short_labels = [col.replace("LBX", "") for col in BIOMARKER_COLUMNS]
    col_width = 9

    header = f"  {'':>12}" + "".join(f"  {lbl:>{col_width}}" for lbl in short_labels)
    print(header)
    print(f"  {'-'*12}" + "".join(f"  {'-'*col_width}" for _ in short_labels))

    for i, col in enumerate(BIOMARKER_COLUMNS):
        row_label = short_labels[i]
        row_values = "".join(
            f"  {corr.loc[col, c]:>{col_width}.3f}" for c in BIOMARKER_COLUMNS
        )
        print(f"  {row_label:>12}{row_values}")

    print()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """Execute the full NHANES preprocessing pipeline."""

    print("\n" + "═" * 70)
    print("  NHANES 2017–2018 Multi-Organ Biomarker Preprocessing")
    print("═" * 70)

    # ── Load all XPT files ────────────────────────────────────────────────────
    print("\n[STEP 1] Loading XPT source files ...")
    frames: list[pd.DataFrame] = []
    for filename, cols in XPT_SOURCES.items():
        try:
            frames.append(load_xpt(filename, cols))
        except (FileNotFoundError, KeyError) as exc:
            print(f"\n  ERROR: {exc}", file=sys.stderr)
            sys.exit(1)

    # ── Merge on SEQN ─────────────────────────────────────────────────────────
    print("\n[STEP 2] Merging datasets on SEQN (inner join) ...")
    merged = merge_datasets(frames)

    # ── Clean ─────────────────────────────────────────────────────────────────
    print("\n[STEP 3] Cleaning dataset ...")
    cleaned = clean_dataset(merged)

    if len(cleaned) == 0:
        print(
            "\n  ERROR: No rows remain after cleaning. "
            "Check that all XPT files are from the same NHANES cycle.",
            file=sys.stderr,
        )
        sys.exit(1)

    # ── Save to CSV ───────────────────────────────────────────────────────────
    print(f"\n[STEP 4] Saving cleaned dataset ...")
    cleaned.to_csv(OUTPUT_FILE, index=False)
    print(f"  Saved → {OUTPUT_FILE}")

    # ── Print summary statistics ──────────────────────────────────────────────
    print("\n[STEP 5] Summary statistics ...")
    print_summary(cleaned)

    print("═" * 70)
    print("  Preprocessing complete.")
    print("═" * 70 + "\n")


if __name__ == "__main__":
    main()
