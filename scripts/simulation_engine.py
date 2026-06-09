"""
simulation_engine.py
====================
Phase 6 — Digital Twin Simulation & Deployment Engine
Digital Human Twin | Multi-Organ Health Simulation

This module integrates the population baseline (NHANES) with the predictive 
models (AKI, Cardiac) from Phase 5 to run "What-If" clinical simulations.

Core Functionality:
    1. Load trained Logistic Regression models (AKI, Cardiac).
    2. Load population-level biomarkers (NHANES winsorized dataset).
    3. Generate a "Digital Twin" for any selected subject.
    4. Execute Stress Scenarios:
       - Alter biomarkers (Creatinine, Troponin) to simulate disease progression.
       - Quantify the shift in risk probability (% change).
    5. Visualization:
       - Risk probability distributions.
       - Comparative "Before vs After" twin dashboard.

Usage:
    python simulation_engine.py

Dependencies:
    pandas, numpy, matplotlib, seaborn, joblib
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

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE_DIR    = os.path.join(BASE_DIR, "baseline_outputs")
CLASSIFIER_DIR  = os.path.join(BASE_DIR, "classifier_outputs")
SIM_OUT_DIR     = os.path.join(BASE_DIR, "simulation_outputs")

os.makedirs(SIM_OUT_DIR, exist_ok=True)

# Data & Model Paths
NHANES_DATA     = os.path.join(BASELINE_DIR, "nhanes_baseline_winsorized.csv")
AKI_MODEL       = os.path.join(CLASSIFIER_DIR, "aki_model.pkl")
CARDIAC_MODEL   = os.path.join(CLASSIFIER_DIR, "cardiac_event_model.pkl")

# Simulation Parameters
X_FEATURES = [
    "mean_creatinine", "max_creatinine", "creatinine_slope",
    "mean_troponin", "max_troponin", "troponin_slope",
    "drug_exposure_flag",
]

# Clinical labels mapping for mapping NHANES data (current state) to the model
# Note: NHANES is cross-sectional; we treat single values as "steady state" 
# by setting slope=0 for the baseline point.
MAPPING_NHANES_TO_FEATURES = {
    "LBXSCR": "mean_creatinine",
    "LBXSCR": "max_creatinine",
    # Slopes are 0 for the steady-state baseline population
}


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 | Loading Engine
# ─────────────────────────────────────────────────────────────────────────────

def load_system() -> tuple[pd.DataFrame, Any, Any]:
    """Load the NHANES dataset and the two predictive models."""
    if not all(os.path.exists(p) for p in [NHANES_DATA, AKI_MODEL, CARDIAC_MODEL]):
        print("ERROR: Incomplete environment. Ensure Phases 3 and 5 ran successfully.")
        sys.exit(1)

    df_pop = pd.read_csv(NHANES_DATA)
    m_aki  = joblib.load(AKI_MODEL)
    m_card = joblib.load(CARDIAC_MODEL)

    print(f"  System Loaded:")
    print(f"    - Population Pool : {len(df_pop):,} twins (NHANES)")
    print(f"    - Risk Models     : AKI (KDIGO), Cardiac (4th UD MI)")
    
    return df_pop, m_aki, m_card


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 | Simulation Core
# ─────────────────────────────────────────────────────────────────────────────

def create_feature_vector(
    creatinine: float, 
    troponin: float, 
    slope_cr: float, 
    slope_tr: float, 
    drug_flag: int = 0
) -> pd.DataFrame:
    """Helper to pack scalars into a single-row DataFrame matching model features."""
    data = {
        "mean_creatinine":    [creatinine],
        "max_creatinine":     [max(creatinine, creatinine + slope_cr)],
        "creatinine_slope":   [slope_cr],
        "mean_troponin":      [troponin],
        "max_troponin":       [max(troponin, troponin + slope_tr)],
        "troponin_slope":     [slope_tr],
        "drug_exposure_flag": [drug_flag]
    }
    return pd.DataFrame(data)[X_FEATURES]


def predict_risks(models: list, feature_df: pd.DataFrame) -> dict[str, float]:
    """Return risk probabilities (0.0 to 1.0) for each model."""
    m_aki, m_card = models
    p_aki  = m_aki.predict_proba(feature_df)[0, 1]
    p_card = m_card.predict_proba(feature_df)[0, 1]
    return {"AKI": p_aki, "Cardiac": p_card}


def run_population_inference(df_pop: pd.DataFrame, models: list) -> pd.DataFrame:
    """Run risk inference across the entire population to find high-risk cohorts."""
    results = []
    # In NHANES (cross-sectional), we assume slope=0 for the initial baseline distribution
    for _, row in df_pop.iterrows():
        feat = create_feature_vector(
            creatinine=row["LBXSCR"],
            troponin=0.01, # Placeholder for NHANES (as Troponin isn't in Cycle J)
            slope_cr=0.0,
            slope_tr=0.0,
            drug_flag=0
        )
        risks = predict_risks(models, feat)
        results.append(risks)
    
    df_results = pd.concat([df_pop, pd.DataFrame(results)], axis=1)
    return df_results


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 | "Digital Twin" Scenario Simulation
# ─────────────────────────────────────────────────────────────────────────────

def run_scenario_demo(df_pop: pd.DataFrame, models: list) -> None:
    """Pick a target twin and simulate a stress scenario."""
    # Pick a random "medium-risk" twin for clear visualization
    target = df_pop[df_pop["LBXSCR"] > 1.0].iloc[0]
    
    print(f"\n{'═'*68}")
    print(f"  STRESS SCENARIO SIMULATION")
    print(f"{'═'*68}")
    print(f"  Target Twin ID  : SEQN {int(target['SEQN'])}")
    print(f"  Age / Sex       : {int(target['RIDAGEYR'])} / {'Male' if target['RIAGENDR']==1 else 'Female'}")
    print(f"  Baseline SCr    : {target['LBXSCR']:.2f} mg/dL")

    scenarios = [
        {"desc": "Initial Baseline", "d_scr": 0.0, "d_trop": 0.0, "drug": 0},
        {"desc": "Acute Kidney Stress (+0.3 SCr)", "d_scr": 0.3, "d_trop": 0.0, "drug": 0},
        {"desc": "Severe Kidney Stress (+0.8 SCr)", "d_scr": 0.8, "d_trop": 0.0, "drug": 1},
        {"desc": "Cardiac Event (Rising Troponin)", "d_scr": 0.0, "d_trop": 0.1, "drug": 0},
    ]

    results = []
    for scn in scenarios:
        feat = create_feature_vector(
            creatinine=target["LBXSCR"],
            troponin=0.01,
            slope_cr=scn["d_scr"],
            slope_tr=scn["d_trop"],
            drug_flag=scn["drug"]
        )
        risks = predict_risks(models, feat)
        results.append({**scn, **risks})

    # Display table
    df_sim = pd.DataFrame(results)
    print("\n  Simulation Results:")
    print(df_sim[["desc", "AKI", "Cardiac"]].to_string(index=False))

    # Visualization
    plot_simulation(df_sim, int(target["SEQN"]))


def plot_simulation(df_sim: pd.DataFrame, seqn: int) -> None:
    """Plot the shift in risk probabilities."""
    fig, ax = plt.subplots(figsize=(10, 5))
    
    x = np.arange(len(df_sim))
    width = 0.35

    ax.bar(x - width/2, df_sim["AKI"], width, label='AKI Risk', color='#4a90d9')
    ax.bar(x + width/2, df_sim["Cardiac"], width, label='Cardiac Risk', color='#e8616e')

    ax.set_ylabel('Probability')
    ax.set_title(f'Digital Twin Risk Trajectory (SEQN {seqn})')
    ax.set_xticks(x)
    ax.set_xticklabels(df_sim["desc"], rotation=15, ha="right")
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    plot_path = os.path.join(SIM_OUT_DIR, f"twin_trajectory_{seqn}.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=120)
    plt.close()
    print(f"\n  Trajectory Chart → {plot_path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("\n" + "═"*68)
    print("  Phase 6 — Digital Twin Simulation Engine")
    print("═"*68)

    # 1. Init
    df_pop, m_aki, m_card = load_system()
    models = [m_aki, m_card]

    # 2. Run scenario
    run_scenario_demo(df_pop, models)

    # 3. Short Export of Risk Pool
    print(f"\n  Exporting Population Risk Heatmap Preview...")
    pop_risk = run_population_inference(df_pop.head(100), models)
    pop_risk.to_csv(os.path.join(SIM_OUT_DIR, "population_baseline_risks.csv"), index=False)

    print("\n" + "═"*68)
    print("  Simulation Complete.")
    print("═"*68 + "\n")

if __name__ == "__main__":
    main()
