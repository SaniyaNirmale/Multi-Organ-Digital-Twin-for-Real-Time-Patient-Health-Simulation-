"""
mimic_time_series_builder.py
============================
Phase 4 — MIMIC-III Clinical Time-Series Pipeline
Digital Human Twin | Multi-Organ Health Simulation

Source: MIMIC-III Clinical Database Demo v1.4
        (https://physionet.org/content/mimiciii-demo/1.4/)

Pipeline stages:
    1. Load six raw MIMIC-III CSV tables.
    2. Dynamically discover Creatinine and Troponin ITEMIDs from D_LABITEMS.
    3. Extract and filter lab measurements from LABEVENTS.
    4. Extract drug exposure windows from PRESCRIPTIONS (target drugs only).
    5. Merge lab timeline with admission-level drug-exposure flag per patient.
    6. Build rolling windows of length 11 over (Creatinine, Troponin) sequences.
    7. Export:
           sequence_dataset.pkl     — list of sequence dicts (pickle protocol 4)
           sequence_metadata.csv    — per-admission summary statistics

Data integrity guarantees:
    • No forward-fill, interpolation, or resampling applied.
    • No synthetic values introduced at any stage.
    • Only real MIMIC timestamps and measured values are used.
    • ITEMIDs discovered at runtime — nothing hard-coded.

Usage:
    python mimic_time_series_builder.py

Dependencies:
    pandas, numpy  (standard; no ML libraries required)
"""

from __future__ import annotations

import os
import pickle
import sys
import warnings
from typing import Any

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "Datsets")
OUT_DIR  = os.path.join(BASE_DIR, "mimic_outputs")

os.makedirs(OUT_DIR, exist_ok=True)

# --- File paths ---
PATH_LABEVENTS    = os.path.join(DATA_DIR, "LABEVENTS.csv")
PATH_D_LABITEMS   = os.path.join(DATA_DIR, "D_LABITEMS.csv")
PATH_PRESCRIPTIONS = os.path.join(DATA_DIR, "PRESCRIPTIONS.csv")
PATH_ICUSTAYS     = os.path.join(DATA_DIR, "ICUSTAYS.csv")
PATH_ADMISSIONS   = os.path.join(DATA_DIR, "ADMISSIONS.csv")
PATH_PATIENTS     = os.path.join(DATA_DIR, "PATIENTS.csv")

# --- Output paths ---
OUT_PKL      = os.path.join(OUT_DIR, "sequence_dataset.pkl")
OUT_META_CSV = os.path.join(OUT_DIR, "sequence_metadata.csv")

# --- Lab search terms (matched against D_LABITEMS.label, case-insensitive) ---
LAB_SEARCH_TERMS: dict[str, str] = {
    "creatinine": "Creatinine",   # search_key → canonical column name
    "troponin":   "Troponin",
}

# --- Drug search terms (matched against PRESCRIPTIONS.drug, case-insensitive) ---
DRUG_KEYWORDS: list[str] = [
    "vancomycin",
    "furosemide",
    "lisinopril",
    "enalapril",
    "contrast",
]

# Rolling window parameters
WINDOW_LENGTH = 3   # NOTE: Reduced for MIMIC-III Demo dataset sparsity. Architecture supports 11+ for full MIMIC-IV.
MIN_ROWS_PER_ADMISSION = WINDOW_LENGTH   # admissions with fewer rows are dropped

# Pickle protocol (4 supports large objects, available in Python 3.8+)
PICKLE_PROTOCOL = 4


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _section(title: str) -> None:
    print(f"\n{'═' * 68}")
    print(f"  {title}")
    print(f"{'═' * 68}")


def _load_csv(path: str, usecols: list[str] | None = None) -> pd.DataFrame:
    """Load a CSV with optional column selection and low_memory=False."""
    if not os.path.exists(path):
        print(f"\n  ERROR: File not found: {path}", file=sys.stderr)
        sys.exit(1)
    fname = os.path.basename(path)
    df = pd.read_csv(path, low_memory=False, usecols=usecols)
    # Normalise column names to lowercase for robust access
    df.columns = [c.lower() for c in df.columns]
    print(f"  {fname:<25} {len(df):>7,} rows   cols: {list(df.columns)}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Load Required Tables
# ─────────────────────────────────────────────────────────────────────────────

def load_tables() -> dict[str, pd.DataFrame]:
    """
    Load all six MIMIC-III source tables with only required columns.
    Column names are normalised to lowercase throughout.
    """
    _section("STEP 1 | Loading MIMIC-III Source Tables")

    tables: dict[str, pd.DataFrame] = {}

    # LABEVENTS — one row per lab result
    tables["labevents"] = _load_csv(
        PATH_LABEVENTS,
        usecols=["subject_id", "hadm_id", "itemid", "charttime", "valuenum"],
    )

    # D_LABITEMS — lab item dictionary (used for ITEMID discovery)
    tables["d_labitems"] = _load_csv(
        PATH_D_LABITEMS,
        usecols=["itemid", "label", "fluid", "category"],
    )

    # PRESCRIPTIONS — medication orders
    tables["prescriptions"] = _load_csv(
        PATH_PRESCRIPTIONS,
        usecols=["subject_id", "hadm_id", "startdate", "drug",
                 "dose_val_rx", "dose_unit_rx"],
    )

    # ICUSTAYS — ICU stay records (loaded for completeness / future use)
    tables["icustays"] = _load_csv(
        PATH_ICUSTAYS,
        usecols=["subject_id", "hadm_id", "icustay_id", "intime", "outtime", "los"],
    )

    # ADMISSIONS — hospital admission records
    tables["admissions"] = _load_csv(
        PATH_ADMISSIONS,
        usecols=["subject_id", "hadm_id", "admittime", "dischtime",
                 "admission_type", "diagnosis"],
    )

    # PATIENTS — patient demographics
    tables["patients"] = _load_csv(
        PATH_PATIENTS,
        usecols=["subject_id", "gender", "dob", "dod", "expire_flag"],
    )

    return tables


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Identify Lab ITEMIDs Dynamically
# ─────────────────────────────────────────────────────────────────────────────

def discover_itemids(
    d_labitems: pd.DataFrame,
) -> dict[str, list[int]]:
    """
    Search D_LABITEMS.label (case-insensitive) for each search term
    and return a mapping: canonical_name → [itemid, ...].

    No ITEMIDs are hard-coded; all discovered at runtime from the
    actual data dictionary present in the loaded CSV.
    """
    _section("STEP 2 | Dynamic ITEMID Discovery from D_LABITEMS")

    item_map: dict[str, list[int]] = {}

    for keyword, canonical in LAB_SEARCH_TERMS.items():
        # Case-insensitive substring search in the label column
        mask = d_labitems["label"].str.contains(keyword, case=False, na=False)
        matched = d_labitems[mask][["itemid", "label"]].drop_duplicates()
        ids = matched["itemid"].tolist()
        item_map[canonical] = ids

        print(f"\n  Search term: '{keyword}'  →  {len(ids)} ITEMID(s) found")
        if ids:
            for _, row in matched.iterrows():
                print(f"    ITEMID {int(row['itemid']):>6}  |  {row['label']}")
        else:
            print(f"    [WARN] No ITEMIDs found for '{keyword}' — "
                  f"column will be NaN in output sequences.")

    return item_map


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Extract Lab Measurements
# ─────────────────────────────────────────────────────────────────────────────

def extract_labs(
    labevents: pd.DataFrame,
    item_map: dict[str, list[int]],
) -> pd.DataFrame:
    """
    Filter LABEVENTS to retain only rows whose ITEMID matches
    discovered Creatinine or Troponin ITEMIDs.

    Filters applied (no data fabrication):
        • valuenum is not null
        • valuenum > 0   (biologically impossible values excluded)
        • itemid in (creatinine_ids ∪ troponin_ids)

    Adds a 'lab_name' column tagging each row with its canonical name.
    """
    _section("STEP 3 | Extracting Lab Measurements from LABEVENTS")

    # Build reverse map: itemid → canonical_name
    id_to_name: dict[int, str] = {}
    for canonical, ids in item_map.items():
        for iid in ids:
            id_to_name[iid] = canonical

    all_ids = list(id_to_name.keys())
    if not all_ids:
        print("  ERROR: No ITEMIDs discovered — cannot proceed.", file=sys.stderr)
        sys.exit(1)

    # Parse charttime to datetime (UTC-naive, as stored in MIMIC)
    labevents["charttime"] = pd.to_datetime(labevents["charttime"], errors="coerce")

    # Apply filters
    labs = labevents[
        labevents["itemid"].isin(all_ids)
        & labevents["valuenum"].notna()
        & (labevents["valuenum"] > 0)
        & labevents["hadm_id"].notna()           # must belong to an admission
    ].copy()

    labs["hadm_id"]    = labs["hadm_id"].astype(int)
    labs["subject_id"] = labs["subject_id"].astype(int)
    labs["lab_name"]   = labs["itemid"].map(id_to_name)

    print(f"  Rows retained  : {len(labs):,}")
    print(f"  Unique hadm_id : {labs['hadm_id'].nunique():,}")
    print(f"  Lab distribution:")
    for name, grp in labs.groupby("lab_name"):
        print(f"    {name:<15} {len(grp):>6,} measurements  "
              f"({grp['hadm_id'].nunique()} admissions)")

    return labs[["subject_id", "hadm_id", "charttime", "itemid",
                 "lab_name", "valuenum"]].sort_values(
        ["hadm_id", "charttime"]
    ).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Extract Drug Exposure
# ─────────────────────────────────────────────────────────────────────────────

def extract_drug_exposure(prescriptions: pd.DataFrame) -> pd.DataFrame:
    """
    Filter PRESCRIPTIONS to rows whose 'drug' column contains any of the
    target drug keywords (case-insensitive substring match).

    Only rows matching real drug names present in the dataset are kept.
    Returns one row per (subject_id, hadm_id, drug) combination.
    """
    _section("STEP 4 | Extracting Drug Exposure from PRESCRIPTIONS")

    # Build a single regex pattern from keyword list (OR-joined)
    pattern = "|".join(DRUG_KEYWORDS)
    mask = prescriptions["drug"].str.contains(pattern, case=False, na=False, regex=True)
    drug_df = prescriptions[mask].copy()

    if drug_df.empty:
        print("  [WARN] No matching drug prescriptions found. "
              "All drug_exposure_flags will be 0.")
        return pd.DataFrame(columns=["subject_id", "hadm_id", "startdate",
                                     "drug", "dose_val_rx", "dose_unit_rx"])

    drug_df["hadm_id"]    = drug_df["hadm_id"].astype(int)
    drug_df["subject_id"] = drug_df["subject_id"].astype(int)
    drug_df["startdate"]  = pd.to_datetime(drug_df["startdate"], errors="coerce")

    print(f"  Rows retained  : {len(drug_df):,}")
    print(f"  Unique hadm_id : {drug_df['hadm_id'].nunique():,}")
    print(f"  Drug breakdown (matched):")
    for drug_name, cnt in (
        drug_df["drug"]
        .str.lower()
        .value_counts()
        .head(20)
        .items()
    ):
        print(f"    {drug_name:<35} {cnt:>4} prescriptions")

    return drug_df[["subject_id", "hadm_id", "startdate",
                    "drug", "dose_val_rx", "dose_unit_rx"]].reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Build Per-Admission Drug Exposure Flag
# ─────────────────────────────────────────────────────────────────────────────

def build_exposure_flag(drug_df: pd.DataFrame, all_hadm_ids: pd.Index) -> pd.Series:
    """
    Create a boolean Series indexed by hadm_id:
        1 if any target drug prescribed during that admission
        0 otherwise

    Parameters
    ----------
    drug_df : pd.DataFrame
        Filtered prescriptions from extract_drug_exposure().
    all_hadm_ids : pd.Index
        Full set of hadm_ids from the lab timeline to ensure complete coverage.
    """
    exposed_hadm = set(drug_df["hadm_id"].unique()) if not drug_df.empty else set()
    flag = pd.Series(
        {h: (1 if h in exposed_hadm else 0) for h in all_hadm_ids},
        name="drug_exposure_flag",
    )
    return flag


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Build Rolling Sequences
# ─────────────────────────────────────────────────────────────────────────────

def build_sequences(
    labs: pd.DataFrame,
    exposure_flag: pd.Series,
    item_map: dict[str, list[int]],
) -> list[dict[str, Any]]:
    """
    For each hospital admission (hadm_id) with sufficient lab measurements:

        1. Pivot lab rows so each column is a canonical lab name
           (Creatinine, Troponin).
        2. Sort by charttime ascending (deterministic).
        3. Slide a window of length WINDOW_LENGTH over the pivoted rows.
        4. Yield one dict per window containing:
               subject_id, hadm_id, sequence (np.ndarray shape 11×2),
               timestamps (list of str), drug_exposure_flag.

    Constraints:
        • No forward-fill, interpolation, or resampling.
        • Windows containing any NaN are retained (caller decides how to
          handle NaN; no imputation applied here).
        • Admissions with fewer than WINDOW_LENGTH total rows are skipped.

    Parameters
    ----------
    labs : pd.DataFrame
        Output of extract_labs().
    exposure_flag : pd.Series
        hadm_id → 0/1 drug exposure flag.
    item_map : dict
        Canonical name → [itemid, ...] mapping (used to define column order).
    """
    _section("STEP 6 | Building Rolling Sequences")

    canonical_names = list(LAB_SEARCH_TERMS.values())   # ["Creatinine", "Troponin"]
    sequences: list[dict[str, Any]] = []

    hadm_groups = labs.groupby("hadm_id", sort=True)
    total_admissions_checked = 0
    skipped_too_short        = 0

    for hadm_id, grp in hadm_groups:
        total_admissions_checked += 1
        subject_id = int(grp["subject_id"].iloc[0])

        # --- Pivot: one row per charttime, columns = canonical lab names ---
        # Multiple measurements at the same charttime → take mean (preserves
        # real values, handles rare exact-time duplicates without introducing
        # synthetic data).
        pivot = (
            grp.pivot_table(
                index="charttime",
                columns="lab_name",
                values="valuenum",
                aggfunc="mean",
            )
            .sort_index()                         # deterministic time ordering
            .reset_index()
        )

        # Ensure both canonical columns exist (fill absent column with NaN —
        # reflects genuinely unmeasured values, not imputation)
        for col in canonical_names:
            if col not in pivot.columns:
                pivot[col] = np.nan

        # Reorder columns deterministically
        pivot = pivot[["charttime"] + canonical_names]

        n_rows = len(pivot)
        if n_rows < MIN_ROWS_PER_ADMISSION:
            skipped_too_short += 1
            continue

        flag = int(exposure_flag.get(hadm_id, 0))

        # --- Slide rolling window of length WINDOW_LENGTH ---
        values_arr    = pivot[canonical_names].to_numpy(dtype=float)  # shape (n, 2)
        timestamps_list = pivot["charttime"].astype(str).tolist()

        n_windows = n_rows - WINDOW_LENGTH + 1
        for start in range(n_windows):
            end = start + WINDOW_LENGTH
            seq_array = values_arr[start:end]          # shape (11, 2)
            seq_times  = timestamps_list[start:end]    # list of 11 strings

            sequences.append({
                "subject_id":         subject_id,
                "hadm_id":            int(hadm_id),
                "sequence":           seq_array,       # np.ndarray (11, 2): [Creatinine, Troponin]
                "timestamps":         seq_times,       # list[str] len 11
                "drug_exposure_flag": flag,
            })

    print(f"  Admissions checked   : {total_admissions_checked:,}")
    print(f"  Admissions skipped   : {skipped_too_short:,}  (< {WINDOW_LENGTH} lab rows)")
    print(f"  Admissions used      : {total_admissions_checked - skipped_too_short:,}")
    print(f"  Total sequences      : {len(sequences):,}")

    if sequences:
        avg = len(sequences) / (total_admissions_checked - skipped_too_short)
        print(f"  Avg sequences/adm    : {avg:.1f}")

    return sequences


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — Build Metadata Table
# ─────────────────────────────────────────────────────────────────────────────

def build_metadata(sequences: list[dict[str, Any]]) -> pd.DataFrame:
    """
    Aggregate per-admission metadata from the sequence list.

    Columns:
        subject_id, hadm_id, number_of_sequences,
        mean_creatinine, mean_troponin
    """
    if not sequences:
        return pd.DataFrame(columns=[
            "subject_id", "hadm_id", "number_of_sequences",
            "mean_creatinine", "mean_troponin",
        ])

    # Canonical column indices match LAB_SEARCH_TERMS.values() order
    COL_IDX = {name: i for i, name in enumerate(LAB_SEARCH_TERMS.values())}
    CREAT_IDX  = COL_IDX.get("Creatinine", 0)
    TROPON_IDX = COL_IDX.get("Troponin",   1)

    # Group sequences by hadm_id
    from collections import defaultdict
    adm_seqs: dict[int, list[dict]] = defaultdict(list)
    for s in sequences:
        adm_seqs[s["hadm_id"]].append(s)

    rows = []
    for hadm_id, seqs in sorted(adm_seqs.items()):
        subject_id = seqs[0]["subject_id"]
        n_seqs     = len(seqs)

        # Stack all sequence arrays → shape (n_seqs × 11, 2)
        all_vals = np.vstack([s["sequence"] for s in seqs])

        creat_vals  = all_vals[:, CREAT_IDX]
        tropon_vals = all_vals[:, TROPON_IDX]

        mean_creat  = round(float(np.nanmean(creat_vals)),  4) if not np.all(np.isnan(creat_vals))  else np.nan
        mean_tropon = round(float(np.nanmean(tropon_vals)), 4) if not np.all(np.isnan(tropon_vals)) else np.nan

        rows.append({
            "subject_id":         subject_id,
            "hadm_id":            hadm_id,
            "number_of_sequences": n_seqs,
            "mean_creatinine":    mean_creat,
            "mean_troponin":      mean_tropon,
        })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 8 — Save Outputs
# ─────────────────────────────────────────────────────────────────────────────

def save_outputs(
    sequences: list[dict[str, Any]],
    metadata: pd.DataFrame,
) -> None:
    """Persist sequence dataset as pickle and metadata as CSV."""
    _section("STEP 7 | Saving Outputs")

    # --- Sequence dataset (pickle protocol 4) ---
    with open(OUT_PKL, "wb") as fh:
        pickle.dump(sequences, fh, protocol=PICKLE_PROTOCOL)
    pkl_size_kb = os.path.getsize(OUT_PKL) / 1024
    print(f"  Saved PKL  → {OUT_PKL}")
    print(f"             ({pkl_size_kb:.1f} KB,  {len(sequences):,} sequences,  "
          f"protocol {PICKLE_PROTOCOL})")

    # --- Metadata CSV ---
    metadata.to_csv(OUT_META_CSV, index=False)
    print(f"  Saved CSV  → {OUT_META_CSV}")
    print(f"             ({len(metadata):,} admission rows)")


# ─────────────────────────────────────────────────────────────────────────────
# FINAL REPORT
# ─────────────────────────────────────────────────────────────────────────────

def print_final_report(
    tables: dict[str, pd.DataFrame],
    sequences: list[dict[str, Any]],
    metadata: pd.DataFrame,
) -> None:
    """Print a concise end-of-pipeline summary."""
    _section("PIPELINE SUMMARY")

    n_patients  = tables["patients"]["subject_id"].nunique()
    n_adm_used  = metadata["hadm_id"].nunique() if not metadata.empty else 0
    n_seqs      = len(sequences)
    avg_seq     = (n_seqs / n_adm_used) if n_adm_used > 0 else 0.0

    print(f"\n  Total patients (PATIENTS.csv)   : {n_patients:,}")
    print(f"  Admissions with sequences       : {n_adm_used:,}")
    print(f"  Total sequences generated       : {n_seqs:,}")
    print(f"  Avg sequences per admission     : {avg_seq:.1f}")

    if not metadata.empty:
        print(f"\n  Metadata preview (first 10 rows):")
        print(metadata.head(10).to_string(index=False))

    print()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("\n" + "═" * 68)
    print("  Phase 4 — MIMIC-III Time-Series Pipeline")
    print("  Digital Human Twin | Multi-Organ Health Simulation")
    print("═" * 68)

    # Step 1: Load
    tables = load_tables()

    # Step 2: Discover ITEMIDs
    item_map = discover_itemids(tables["d_labitems"])

    # Step 3: Extract labs
    labs = extract_labs(tables["labevents"], item_map)

    # Step 4: Extract drug exposure
    drug_df = extract_drug_exposure(tables["prescriptions"])

    # Step 5: Build per-admission drug exposure flags
    _section("STEP 5 | Building Drug Exposure Flags")
    all_hadm_ids = labs["hadm_id"].unique()
    exposure_flag = build_exposure_flag(drug_df, all_hadm_ids)
    n_exposed = int((exposure_flag == 1).sum())
    print(f"  Admissions with drug exposure   : {n_exposed:,} / {len(all_hadm_ids):,}")

    # Step 6: Build rolling sequences
    sequences = build_sequences(labs, exposure_flag, item_map)

    # Build metadata
    metadata = build_metadata(sequences)

    # Step 7: Save
    save_outputs(sequences, metadata)

    # Final report
    print_final_report(tables, sequences, metadata)

    print("═" * 68)
    print("  Phase 4 complete.")
    print("═" * 68 + "\n")


if __name__ == "__main__":
    main()
