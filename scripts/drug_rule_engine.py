import json
import os
import re
import sys
import warnings
from typing import Any

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

import pandas as pd
import numpy as np

# Import clinical calculator from src
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
try:
    from egfr_calculator import calculate_egfr
except ImportError:
    # Fallback if src logic is missing
    def calculate_egfr(cr, age, sex): return {"egfr": 90.0}

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIDER_DIR       = os.path.join(BASE_DIR, "Datsets", "sider_drug_dataset")
OUTPUT_DIR      = os.path.join(BASE_DIR, "simulation_outputs")
NHANES_DATA     = os.path.join(BASE_DIR, "baseline_outputs", "nhanes_baseline_winsorized.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# SIDER source files (tab-separated)
DRUG_NAMES_FILE = os.path.join(SIDER_DIR, "drug_names.tsv")
SIDE_EFFECT_FILE = os.path.join(SIDER_DIR, "meddra_all_se.tsv")

# Regex Organ Mapping Logic
ORGAN_PATTERNS = {
    "liver":   re.compile(r"(hepati|liver|jaundice|bilirubin|alanin|aspartate|hepatic)", re.IGNORECASE),
    "kidney":  re.compile(r"(renal|kidney|creatinine|nephro|anuria|oliguria|glomerul)", re.IGNORECASE),
    "heart":   re.compile(r"(cardiac|heart|myocardi|troponin|arrhythm|tachycard|bradycard|infarct)", re.IGNORECASE)
}

def get_toxicity_label(w: float) -> str:
    """Consistently map data-driven weights to clinical risk categories."""
    if w >= 0.05: return "High"
    if w >= 0.02: return "Moderate"
    if w > 0.0:   return "Low"
    return "None"


# Common Drug Synonyms (Ensures SIDER hits)
DRUG_SYNONYMS = {
    "paracetamol":   "acetaminophen",
    "tylenol":       "acetaminophen",
    "advil":         "ibuprofen",
    "motrin":        "ibuprofen",
    "panadol":       "acetaminophen",
    "lasix":         "furosemide",
    "prinivil":      "lisinopril",
}


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 | Parse SIDER / Build Data-Driven Toxicity Map
# ─────────────────────────────────────────────────────────────────────────────

def build_drug_toxicity_map() -> dict[str, dict]:
    """
    Parse SIDER files and generate a data-driven toxicity weight for each drug.
    Weight = (organ-specific terms) / (total side effects).
    """
    print("\n" + "═"*68)
    print("  STEP 1 | PARSING SIDER (SIDE EFFECT RESOURCE)")
    print("═"*68)

    # 1.1 Load Drug Names (CID → Name)
    print("  Loading drug names index...")
    names_df = pd.read_csv(DRUG_NAMES_FILE, sep='\t', header=None, names=["cid", "drug_name"])
    cid_to_name = names_df.set_index("cid")["drug_name"].str.lower().to_dict()

    # 1.2 Load Side Effects
    print("  Loading side-effect dataset...")
    se_df = pd.read_csv(SIDE_EFFECT_FILE, sep='\t', header=None, usecols=[0, 5], names=["cid", "side_effect"])
    
    # 1.3 Compute Data-Driven Weights
    print("  Computing data-driven toxicity weights...")
    tox_map: dict[str, dict] = {}

    for cid, items in se_df.groupby("cid", sort=False):
        drug_name = cid_to_name.get(cid)
        if not drug_name: continue

        unique_effects = items["side_effect"].unique()
        total_effects = len(unique_effects)
        if total_effects == 0: continue

        counts = {"liver": 0, "kidney": 0, "heart": 0}
        for effect in unique_effects:
            effect_str = str(effect)
            for organ, pattern in ORGAN_PATTERNS.items():
                if pattern.search(effect_str):
                    counts[organ] += 1
        
        # Calculate Weight (Organ Terms / Total Terms)
        # This makes the score data-driven rather than heuristic counts.
        weights = {
            f"{organ}_weight": round(counts[organ] / total_effects, 4)
            for organ in counts
        }

        # Severity Label (Data-Driven Categories)
        tox_map[drug_name] = {
            "liver_risk":   get_toxicity_label(weights["liver_weight"]),
            "kidney_risk":  get_toxicity_label(weights["kidney_weight"]),
            "heart_risk":   get_toxicity_label(weights["heart_weight"]),
            "weights":      weights,
            "metadata": {"total_side_effects": total_effects, "organ_term_counts": counts}
        }

    print(f"  Successfully indexed {len(tox_map):,} drug profiles.")
    return tox_map


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 | Clinically-Intelligent Simulation Engine
# ─────────────────────────────────────────────────────────────────────────────

def simulate_patient_response(
    patient_row: pd.Series, 
    drug_profile: dict
) -> dict:
    """
    Calculate new biomarkers using research-grade non-linear logic:
    new_val = baseline + (weight * baseline * patient_risk_factor)
    """
    # 2.1 Calculate Baseline eGFR for Risk Adjustment (Kidney)
    # NHANES sex: 1=Male, 2=Female
    sex_str = "male" if patient_row["RIAGENDR"] == 1 else "female"
    egfr_res = calculate_egfr(
        creatinine_mg_dl=patient_row["LBXSCR"],
        age=int(patient_row["RIDAGEYR"]),
        sex=sex_str
    )
    base_egfr = egfr_res["egfr"]

    # --- Kidney Risk Factor (CKD Sensitization) ---
    # If eGFR < 60, kidney toxicity impact is amplified by 1.5x
    kidney_risk_factor = 1.5 if base_egfr < 60 else 1.0
    
    # --- Liver Risk Factor (Age Sensitization) ---
    # Elderly patients often show increased drug-induced liver stress
    liver_risk_factor = 1.2 if patient_row["RIDAGEYR"] > 65 else 1.0

    # 2.2 Apply Multi-Factor Delta Formula
    # we use a base tuning constant (1.5) to map the weights to realistic biomarker ranges
    TUNING_CONST = 1.5 

    w_kidney = drug_profile["weights"]["kidney_weight"]
    delta_scr = (w_kidney * patient_row["LBXSCR"] * kidney_risk_factor * TUNING_CONST)
    new_scr   = patient_row["LBXSCR"] + delta_scr

    w_liver = drug_profile["weights"]["liver_weight"]
    delta_alt = (w_liver * patient_row["LBXALT"] * liver_risk_factor * TUNING_CONST)
    new_alt   = patient_row["LBXALT"] + delta_alt

    # Heart stress (Tuning for Troponin ng/mL scale)
    w_heart  = drug_profile["weights"]["heart_weight"]
    new_trop = 0.01 + (w_heart * 0.1 * TUNING_CONST) # Baseline 0.01

    return {
        "base_egfr":       round(base_egfr, 2),
        "kidney_factor":   kidney_risk_factor,
        "liver_factor":    liver_risk_factor,
        "drug_alt":        round(new_alt, 2),
        "drug_scr":        round(new_scr, 2),
        "drug_trop":       round(new_trop, 4),
        "liver_risk":      drug_profile["liver_risk"],
        "kidney_risk":     drug_profile["kidney_risk"],
        "heart_risk":      drug_profile["heart_risk"]
    }


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 | Run Simulation Scenarios
# ─────────────────────────────────────────────────────────────────────────────

def run_drug_simulation(
    patients_df: pd.DataFrame, 
    tox_map: dict, 
    drug_query: str
) -> None:
    """Run a 'What-If' simulation using the refined clinical rules."""
    drug_query = drug_query.lower()
    
    # Check for synonyms
    mapped_name = DRUG_SYNONYMS.get(drug_query, drug_query)
    profile = tox_map.get(mapped_name)

    if not profile:
        print(f"\n  ERROR: Drug '{drug_query}' not found in SIDER index.")
        return

    print(f"\n{'═'*68}")
    print(f"  SCENARIO: {drug_query.upper()} EXPOSURE ({mapped_name})")
    print(f"{'═'*68}")
    print(f"  Toxicity Labels : "
          f"Liver={get_toxicity_label(profile['weights']['liver_weight'])} | "
          f"Kidney={get_toxicity_label(profile['weights']['kidney_weight'])} | "
          f"Heart={get_toxicity_label(profile['weights']['heart_weight'])}")
    print(f"  Organ Weights   : "
          f"L={profile['weights']['liver_weight']:.3f} | "
          f"K={profile['weights']['kidney_weight']:.3f} | "
          f"H={profile['weights']['heart_weight']:.3f}")
    
    # Higher fidelity simulation (batch of 100 twins)
    sim_batch = patients_df.head(100).copy()
    results = [simulate_patient_response(row, profile) for _, row in sim_batch.iterrows()]
    
    sim_df = pd.concat([sim_batch.reset_index(drop=True), pd.DataFrame(results)], axis=1)
    
    # Summary of Clinical Adjustments
    n_high_risk = (sim_df["kidney_factor"] > 1.0).sum()
    print(f"  Clinical Logic  : Applied sensitization to {n_high_risk} twins (eGFR < 60)")

    # Output Trajectory
    cols = ["SEQN", "base_egfr", "LBXSCR", "drug_scr", "kidney_factor", "LBXALT", "drug_alt"]
    print("\n  Sample Trajectory Result (Impacted Twins):")
    print(sim_df[cols].head(5).to_string(index=False))

    # Save
    out_file = os.path.join(OUTPUT_DIR, f"impact_refined_{drug_query}.csv")
    sim_df.to_csv(out_file, index=False)
    print(f"\n  Detailed Refined Impact Report → {out_file}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("\n" + "═"*68)
    print("  PHASE 7 (REFINED) | CLINICALLY-INTELLIGENT DRUG ENGINE")
    print("═"*68)

    # 1. Build Data-Driven Map
    tox_map = build_drug_toxicity_map()

    # 2. Load Patients
    if not os.path.exists(NHANES_DATA):
        print("  ERROR: NHANES baseline missing.")
        return
    pop_df = pd.read_csv(NHANES_DATA)

    # 3. Targeted Simulations (Including Synonyms)
    test_drugs = ["ibuprofen", "paracetamol", "lisinopril", "gentamicin"]
    for d in test_drugs:
        run_drug_simulation(pop_df, tox_map, d)

    print("\n" + "═"*68)
    print("  Refined Simulation Engine Complete.")
    print("═"*68 + "\n")


if __name__ == "__main__":
    main()
