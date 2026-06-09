"""
interaction_engine.py
=====================
Phase 7 — Cross-Organ Interaction Engine
Digital Human Twin | Multi-Organ Health Simulation

This module models the physiological dependencies between the Kidney, Liver,
and Heart. It goes beyond independent toxicity to simulate "Multi-Organ 
Failure" scenarios (e.g., Cardiorenal Syndrome).

Core Clinical Logic:
    1. Cardio-Renal Logic: Cardiac stress → reduced renal blood flow → increased SCr.
    2. Liver-Metabolism Logic: Liver impairment → reduced drug metabolism → drug accumulation.
    3. Renal-Clearance Logic: Kidney impairment → reduced drug clearance → systemic toxicity.

Mathematical Framework:
    A deterministic [3x3] NumPy interaction matrix resolves secondary organ stress.
    new_state = interaction_matrix @ organ_state

Usage:
    python interaction_engine.py

Dependencies:
    numpy, pandas
"""

from __future__ import annotations

import sys
import warnings

import numpy as np

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CLINICAL CONSTANTS & THRESHOLDS
# ─────────────────────────────────────────────────────────────────────────────

ALT_ULN_DEFAULT      = 40.0   # Upper Limit of Normal for ALT (U/L)
TROPONIN_URL_DEFAULT = 0.04   # 99th percentile URL for Troponin (ng/mL)
EGFR_CKD_THRESHOLD   = 60.0   # Chronic Kidney Disease threshold

# Interaction Matrix (Encodes Physiological Coupling Strength between organs)
# Row 0: Kidney affects | Row 1: Liver affects | Row 2: Heart affects
# M[i, j] represents how much organ j affects organ i
INTERACTION_MATRIX = np.array([
    [1.0, 0.2, 0.3],   # Kidney state influenced by Liver (0.2) and Heart (0.3)
    [0.3, 1.0, 0.2],   # Liver state influenced by Kidney (0.3) and Heart (0.2)
    [0.4, 0.3, 1.0]    # Heart state influenced by Kidney (0.4) and Liver (0.3)
])


# ─────────────────────────────────────────────────────────────────────────────
# CORE ENGINE FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def compute_interaction_effects(
    patient_data: dict[str, float], 
    toxicity_weights: dict[str, float],
    dose_multiplier: float = 1.0
) -> tuple[np.ndarray, list[str]]:
    """
    Adjust weights based on patient state and calculate the organ stress/healing vector.
    Weights can be positive (toxic) or negative (therapeutic).
    """
    logs = []
    
    # Extract weights and scale by dose
    w_k = toxicity_weights.get("kidney_weight", 0.0) * dose_multiplier
    w_l = toxicity_weights.get("liver_weight", 0.0) * dose_multiplier
    w_h = toxicity_weights.get("heart_weight", 0.0) * dose_multiplier

    is_treatment = toxicity_weights.get("is_treatment", False)

    # 1.1 LIVER -> DRUG ACCUMULATION / EFFECTIVENESS
    if patient_data.get("alt", 0) > (3 * ALT_ULN_DEFAULT):
        # Impaired liver reduces activation for treatments (making them weaker)
        # but increases tox for stressors (making them more dangerous)
        multiplier = 0.6 if is_treatment else 1.4
        w_k *= multiplier
        w_l *= multiplier
        w_h *= multiplier
        if is_treatment:
            logs.append(f"  [SIGNAL] Impaired hepatic metabolism reduced therapeutic efficacy by 40%")
        else:
            logs.append(f"  [SIGNAL] Hepatic impairment increased systemic drug stress by 40%")

    # 1.2 KIDNEY -> DRUG CLEARANCE
    if patient_data.get("egfr", 90) < EGFR_CKD_THRESHOLD:
        multiplier = 0.8 if is_treatment else 1.2
        w_k *= multiplier
        w_l *= multiplier
        w_h *= multiplier
        logs.append(f"  [SIGNAL] Renal insufficiency (eGFR < 60) adjusted drug plasma levels.")

    # 1.3 CARDIO -> KIDNEY (Direct Stressor - only for toxins)
    init_kidney_stress = w_k
    if not is_treatment and patient_data.get("troponin", 0) > TROPONIN_URL_DEFAULT:
        init_kidney_stress += 0.15
        logs.append("  [SIGNAL] Secondary Kidney stress applied due to Cardiac strain.")

    # Create Initial State Vector [Kidney, Liver, Heart]
    organ_state = np.array([init_kidney_stress, w_l, w_h])

    # Resolving Cross-Organ Dependencies
    final_stress_vector = INTERACTION_MATRIX @ organ_state
    
    # Clip logic
    if is_treatment:
        # For treatments, we MUST ensure the vector remains negative or zero (healing)
        final_stress_vector = np.minimum(final_stress_vector, 0)
        # Cap therapeutic effect at 5% biomarker reduction per step to keep it realistic
        final_stress_vector = np.maximum(final_stress_vector, -0.05)
    else:
        # For toxins, we ensure it's positive (stress)
        final_stress_vector = np.maximum(final_stress_vector, 0)
        final_stress_vector = np.minimum(final_stress_vector, 0.2)
    
    return final_stress_vector, logs


def calculate_simulation_confidence(patient_data: dict, logs: list[str]) -> float:
    """
    Quantifies the reliability of the twin simulation.
    Deducts points for missing data or extreme physiological outliers.
    """
    base_conf = 1.0
    essential = ["age", "sex", "creatinine", "alt", "troponin"]
    missing = [f for f in essential if f not in patient_data or patient_data[f] is None]
    
    base_conf -= (len(missing) * 0.15)
    
    # Deduct for extreme outliers where models are less calibrated
    if patient_data.get("creatinine", 1.0) > 4.0: base_conf -= 0.1
    if patient_data.get("alt", 40.0) > 500: base_conf -= 0.1
    
    return max(0.1, round(base_conf, 2))


def apply_cross_organ_adjustment(
    patient_data: dict[str, float], 
    systemic_vector: np.ndarray
) -> dict[str, float]:
    """
    Step 3: Update baseline biomarkers using the derived systemic vector.
    vector > 0 -> Stress (Biomarker rises)
    vector < 0 -> Healing (Biomarker falls)
    """
    k_val, l_val, h_val = systemic_vector

    # SCr Update
    cr_base = patient_data.get("creatinine", 1.1)
    cr_new = cr_base + (k_val * cr_base)
    cr_new = max(0.4, min(cr_new, cr_base * 2.0))
    
    # ALT Update
    alt_base = patient_data.get("alt", 35.0)
    alt_new = alt_base + (l_val * alt_base)
    alt_new = max(5.0, min(alt_new, alt_base * 2.0))
    
    # Troponin Update
    trop_base = patient_data.get("troponin", 0.012)
    if h_val < 0:
        trop_new = trop_base + (h_val * trop_base)
    else:
        trop_new = trop_base + (h_val * 0.1)
    
    trop_new = max(0.005, min(trop_new, 1.0)) 

    return {
        "creatinine_new": round(cr_new, 4),
        "alt_new":        round(alt_new, 2),
        "troponin_new":   round(trop_new, 4),
        "interaction_summary": {
            "kidney_stress_final": round(k_val, 4),
            "liver_stress_final":  round(l_val, 4),
            "heart_stress_final":  round(h_val, 4)
        }
    }



def run_interaction_simulation(
    patient: dict[str, float], 
    drug_profile: dict[str, float],
    dose_multiplier: float = 1.0
) -> dict:
    """
    Execute a complete cross-organ simulation for a single patient profile.
    """
    # 1. Compute Interactions
    stress_vec, logs = compute_interaction_effects(patient, drug_profile, dose_multiplier)

    # 2. Apply Adjustments
    output = apply_cross_organ_adjustment(patient, stress_vec)

    # 3. Trust & Reliability Scoring
    confidence = calculate_simulation_confidence(patient, logs)
    
    # 4. Mechanistic Logic (Why did this happen?)
    mechanisms = []
    if any("Liver impairment" in l for l in logs):
        mechanisms.append("Cytochrome P450 Metabolic Saturation (Hepatic Overload)")
    if any("Cardiac stress" in l for l in logs):
        mechanisms.append("Type 2 Cardiorenal Syndrome (Hemodynamic Feedback)")
    if any("Reduced Kidney function" in l for l in logs):
        mechanisms.append("Renal Clearance Attenuation (Systemic Drug Accumulation)")

    # Combined final dict
    result = {
        "subject_id": patient.get("subject_id", "N/A"),
        "confidence_score": confidence,
        "trust_level": "High" if confidence > 0.8 else ("Moderate" if confidence > 0.5 else "Low (Data Insufficiency)"),
        "mechanisms": mechanisms or ["Baseline Physiological Homeostasis"],
        "before": {
            "creatinine": patient.get("creatinine", 1.1),
            "alt":        patient.get("alt", 35.0),
            "troponin":   patient.get("troponin", 0.012)
        },
        "after": {
            "creatinine": output.get("creatinine_new", 1.1),
            "alt":        output.get("alt_new", 35.0),
            "troponin":   output.get("troponin_new", 0.012)
        },
        "simulation_logs": logs,
        "stress_metrics": output["interaction_summary"]
    }
    
    return result


def run_longitudinal_projection(
    patient: dict[str, float],
    drug_profile: dict[str, float],
    dose_multiplier: float = 1.0,
    weeks: int = 24
) -> list[dict]:
    """
    Predict the future state of biomarkers over a 6-month period.
    Increased rate of change for UI visibility (1.5x per week).
    """
    history = []
    current_patient = patient.copy()
    
    # Pre-calculate steady-state stress vector
    stress_vec, _ = compute_interaction_effects(current_patient, drug_profile, dose_multiplier)
    
    # Accelerated stress for visible day-by-day changes
    weekly_stress = stress_vec * 1.5
    
    for w in range(weeks + 1):
        # Apply adjustment
        adj = apply_cross_organ_adjustment(current_patient, weekly_stress)
        
        entry = {
            "week":       w,
            "creatinine": adj["creatinine_new"],
            "alt":        adj["alt_new"],
            "troponin":   adj["troponin_new"],
            "ast":        adj["alt_new"] * 0.9, # Clinical heuristic for AST trend
            "bilirubin":  current_patient.get("bilirubin", 1.0),
            "egfr":       adj.get("egfr_new", current_patient.get("egfr", 75))
        }
        history.append(entry)
        
        # Update current patient for next step
        current_patient["creatinine"] = adj["creatinine_new"]
        current_patient["alt"]        = adj["alt_new"]
        current_patient["troponin"]   = adj["troponin_new"]
        current_patient["egfr"]       = entry["egfr"]
        
    return history


# ─────────────────────────────────────────────────────────────────────────────
# DEMO & VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("\n" + "═"*68)
    print("  Phase 7 | Cross-Organ Interaction Simulation")
    print("═"*68)

    # 1. Test Case: Patient with Cardiorenal Syndrome & Hepatic Impairment
    # This patient has low eGFR and high ALT, and they are taking a 
    # drug with moderate toxicity profile.
    
    patient = {
        "subject_id": 99901,
        "creatinine": 1.2,
        "alt":        150.0,   # Impaired ( > 3x 40)
        "troponin":   0.09,    # Elevated ( > 0.04)
        "egfr":       45.0     # CKD range ( < 60)
    }

    drug_profile = {
        "kidney_weight": 0.05,
        "liver_weight":  0.03,
        "heart_weight":  0.01
    }

    print("\n  [INITIAL STATE]")
    print(f"    Creatinine: {patient['creatinine']} | ALT: {patient['alt']} | Troponin: {patient['troponin']}")
    print(f"    eGFR: {patient['egfr']} (Kidney Impaired)")

    # Execution
    sim_result = run_interaction_simulation(patient, drug_profile)

    # Detailed Logs
    print("\n  [PHYSIOLOGICAL FEEDBACK]")
    for log in sim_result["simulation_logs"]:
        print(log)

    print("\n  [SIMULATED SHIFT (AFTER INTERACTIONS)]")
    before = sim_result["before"]
    after  = sim_result["after"]
    
    print(f"    Creatinine: {before['creatinine']} → {after['creatinine']} (+{((after['creatinine']-before['creatinine'])/before['creatinine']*100):.1f}%)")
    print(f"    ALT       : {before['alt']} → {after['alt']} (+{((after['alt']-before['alt'])/before['alt']*100):.1f}%)")
    print(f"    Troponin  : {before['troponin']} → {after['troponin']} (Secondary stress applied)")

    print(f"\n  [FINAL ORGAN STRESS VECTOR]")
    print(f"    Kidney: {sim_result['stress_metrics']['kidney_stress_final']:.4f}")
    print(f"    Liver : {sim_result['stress_metrics']['liver_stress_final']:.4f}")
    print(f"    Heart : {sim_result['stress_metrics']['heart_stress_final']:.4f}")

    print("\n" + "═"*68)
    print("  Interaction Simulation Complete.")
    print("═"*68 + "\n")


if __name__ == "__main__":
    main()
