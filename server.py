"""
server.py
=========
BioTwin Core API  --  Phase-Integrated Digital Health Twin (FastAPI)

Routes:
    GET  /api/v1/health          -> backend status
    POST /api/v1/calculate       -> Phase 1-2 (eGFR, Liver, Cardiac scoring)
    GET  /api/v1/baseline        -> Phase 3 (NHANES population stats)
    POST /api/v1/predict         -> Phase 5 (AKI + Cardiac ML risk)
    POST /api/v1/explain         -> Phase 5 XAI (SHAP feature contributions)
    GET  /api/v1/drugs           -> Phase 6 (SIDER drug toxicity lookup)
    POST /api/v1/simulate        -> Phase 7 (Cross-organ drug stress simulation)
    POST /api/v1/extract         -> Phase 8 (Medical Report Extraction - PDF/Image/Text)
    POST /api/v1/patient/save    -> Save patient assessment to local history
    GET  /api/v1/patient/history -> Retrieve saved patient history

Usage:
    python server.py  (http://127.0.0.1:8000)
"""

from __future__ import annotations

import os
import re
import sys
import json
import sqlite3
import warnings
import datetime
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# ── Local module path ──────────────────────────────────────────────────────────
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from egfr_calculator    import calculate_egfr
from liver_scoring      import assess_liver_injury
from cardiac_scoring    import assess_cardiac_injury
from organ_health_engine import compute_organ_health, assess_cross_organ_syndromes
from interaction_engine import run_interaction_simulation, run_longitudinal_projection
from report_extractor   import extract_from_file
from explainability      import run_what_if_analysis

from audit_trail        import log_prediction, get_audit_trail, generate_audit_pdf
from trajectory_engine import get_trajectory_forecast, get_multi_organ_forecast
from cohort_engine import get_cohort_benchmark

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
CLASSIFIER_DIR = os.path.join(BASE_DIR, "classifier_outputs")
BASELINE_DIR   = os.path.join(BASE_DIR, "baseline_outputs")
SIDER_DIR      = os.path.join(BASE_DIR, "Datsets", "sider_drug_dataset")
DB_PATH        = os.path.join(BASE_DIR, "patient_history.db")
AUDIT_PDF_DIR  = os.path.join(BASE_DIR, "audit_reports")

os.makedirs(BASELINE_DIR, exist_ok=True)
os.makedirs(CLASSIFIER_DIR, exist_ok=True)
os.makedirs(AUDIT_PDF_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# APP INIT (Must be before decorators)
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(title="BioTwin Core API", version="2.0.0", docs_url="/docs")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static/baseline",    StaticFiles(directory=BASELINE_DIR), name="baseline")
app.mount("/static/audits",      StaticFiles(directory=AUDIT_PDF_DIR), name="audits")

@app.post("/api/v1/forecast-lstm")
async def forecast_lstm(biomarkers: dict):
    """
    Objective 5: Time-Based Disease Progression (LSTM)
    Predicts ALT(t+1), Creatinine(t+1), Troponin(t+1) based on past steps.
    """
    # Simulate past 10 steps based on current values for demonstration
    base = [biomarkers.get('alt', 34), biomarkers.get('creatinine', 1.1), biomarkers.get('troponin', 0.012)]
    history = []
    for i in range(10):
        # Create a realistic jittery history leading up to current
        step = [val * (0.9 + i*0.01 + np.random.normal(0, 0.02)) for val in base]
        history.append(step)
    
    forecast = get_multi_organ_forecast(history)
    return forecast

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# LOAD PHASE 5 MODELS
# ─────────────────────────────────────────────────────────────────────────────
try:
    AKI_MODEL  = joblib.load(os.path.join(CLASSIFIER_DIR, "aki_model.pkl"))
    CARD_MODEL = joblib.load(os.path.join(CLASSIFIER_DIR, "cardiac_event_model.pkl"))
    print("  [OK] Phase 5 models loaded (AKI + Cardiac Event).")
except Exception as e:
    print(f"  [WARN] Phase 5 models not found: {e}")
    AKI_MODEL  = None
    CARD_MODEL = None

# ─────────────────────────────────────────────────────────────────────────────
# BUILD SIDER DRUG INDEX  (lazy-load once at startup)
# ─────────────────────────────────────────────────────────────────────────────
DRUG_TOX_MAP: dict[str, dict] = {}
DRUG_SYNONYMS = {
    "paracetamol": "acetaminophen",
    "tylenol":     "acetaminophen",
    "advil":       "ibuprofen",
    "motrin":      "ibuprofen",
    "panadol":     "acetaminophen",
    "lasix":       "furosemide",
    "prinivil":    "lisinopril",
}
ORGAN_PATTERNS = {
    "liver":  re.compile(r"(hepati|liver|jaundice|bilirubin|alanin|aspartate|hepatic)", re.IGNORECASE),
    "kidney": re.compile(r"(renal|kidney|creatinine|nephro|anuria|oliguria|glomerul)",  re.IGNORECASE),
    "heart":  re.compile(r"(cardiac|heart|myocardi|troponin|arrhythm|tachycard|bradycard|infarct)", re.IGNORECASE),
}

def _get_tox_label(w: float) -> str:
    if w >= 0.05: return "High"
    if w >= 0.02: return "Moderate"
    if w >  0.0:  return "Low"
    return "None"

def _build_sider_index() -> None:
    """Parse SIDER TSV files and populate DRUG_TOX_MAP at startup."""
    global DRUG_TOX_MAP
    names_f = os.path.join(SIDER_DIR, "drug_names.tsv")
    se_f    = os.path.join(SIDER_DIR, "meddra_all_se.tsv")

    if not (os.path.exists(names_f) and os.path.exists(se_f)):
        print("  [WARN] SIDER dataset files not found. Drug lookup disabled.")
        return

    print("  [SIDER] Loading drug index…")
    names_df   = pd.read_csv(names_f, sep="\t", header=None, names=["cid","name"])
    cid_to_name = names_df.set_index("cid")["name"].str.lower().to_dict()

    se_df = pd.read_csv(se_f, sep="\t", header=None, usecols=[0, 5], names=["cid","side_effect"])

    tox: dict[str, dict] = {}
    for cid, grp in se_df.groupby("cid", sort=False):
        drug = cid_to_name.get(cid)
        if not drug:
            continue
        effects = grp["side_effect"].unique()
        total   = len(effects)
        if total == 0:
            continue
        counts = {o: 0 for o in ORGAN_PATTERNS}
        for eff in effects:
            for organ, pat in ORGAN_PATTERNS.items():
                if pat.search(str(eff)):
                    counts[organ] += 1
        weights = {f"{o}_weight": round(counts[o] / total, 4) for o in counts}
        tox[drug] = {
            "weights":     weights,
            "liver_risk":  _get_tox_label(weights["liver_weight"]),
            "kidney_risk": _get_tox_label(weights["kidney_weight"]),
            "heart_risk":  _get_tox_label(weights["heart_weight"]),
            "total_side_effects": total,
            "organ_counts": counts,
        }
    DRUG_TOX_MAP = tox
    print(f"  [SIDER] Indexed {len(DRUG_TOX_MAP):,} drug profiles.")

# TREATMENT PROFILES (Therapeutic drugs that reduce stress/biomarkers)
TREATMENT_PROFILES = {
    "silymarin":   {"kidney_weight": -0.02, "liver_weight": -0.15, "heart_weight": -0.01, "is_treatment": True},
    "ramipril":    {"kidney_weight": -0.08, "liver_weight": -0.01, "heart_weight": -0.12, "is_treatment": True},
    "lisinopril":  {"kidney_weight": -0.08, "liver_weight": -0.01, "heart_weight": -0.12, "is_treatment": True},
    "metformin":   {"kidney_weight": -0.02, "liver_weight": -0.05, "heart_weight": -0.03, "is_treatment": True},
    "furosemide":  {"kidney_weight": -0.05, "liver_weight": 0.0,    "heart_weight": -0.10, "is_treatment": True},
    "insulin":     {"kidney_weight": -0.01, "liver_weight": -0.02, "heart_weight": -0.01, "is_treatment": True},
}

_build_sider_index()

# ── NEW IMAGE CLASSIFIER INIT ──────────────────────────────────────────────


def _init_db() -> None:
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS assessments (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            ts        TEXT    NOT NULL,
            patient   TEXT    NOT NULL,
            results   TEXT    NOT NULL
        )
    """)
    con.commit()
    con.close()

_init_db()

# ─────────────────────────────────────────────────────────────────────────────
# HELPER — build ML feature vector
# ─────────────────────────────────────────────────────────────────────────────
def _ml_features(creatinine: float, troponin: float,
                 slope_cr: float = 0.0, slope_tr: float = 0.0,
                 drug_flag: int = 0) -> np.ndarray:
    return np.array([[
        creatinine,
        max(creatinine, creatinine + slope_cr),
        slope_cr,
        troponin,
        max(troponin, troponin + slope_tr),
        slope_tr,
        drug_flag,
    ]])

# ─────────────────────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/api/v1/health")
def health_check():
    return {
        "status":        "active",
        "phases":        "1-7 integrated",
        "models_loaded": AKI_MODEL is not None,
        "sider_drugs":   len(DRUG_TOX_MAP),
    }


# ── Phase 1-2 : Full Clinical Assessment ──────────────────────────────────────
@app.post("/api/v1/calculate")
async def calculate_base(data: dict):
    """
    Required fields:
        creatinine (float) mg/dL
        age        (int)   years ≥ 18
        sex        (str)   'male' | 'female'
        alt        (float) U/L
        ast        (float) U/L
        troponin   (float) ng/mL
    """
    required = ["creatinine", "age", "sex", "alt", "ast", "troponin"]
    missing  = [f for f in required if f not in data or data[f] == "" or data[f] is None]
    if missing:
        raise HTTPException(422, detail=f"Missing or empty fields: {missing}")

    try:
        kidney  = calculate_egfr(
            creatinine_mg_dl=float(data["creatinine"]),
            age=int(data["age"]),
            sex=str(data["sex"]).strip().lower(),
        )
        liver   = assess_liver_injury(
            alt=float(data["alt"]),
            ast=float(data["ast"]),
        )
        cardiac = assess_cardiac_injury(troponin=float(data["troponin"]))

        return {"kidney": kidney, "liver": liver, "cardiac": cardiac}

    except (ValueError, TypeError) as e:
        raise HTTPException(400, detail=str(e))
    except Exception as e:
        raise HTTPException(500, detail=f"Calculation error: {e}")


# ── Phase 3 : NHANES Baseline ─────────────────────────────────────────────────
@app.get("/api/v1/baseline")
async def get_baseline():
    stats_file = os.path.join(BASELINE_DIR, "nhanes_baseline_statistics.csv")
    if not os.path.exists(stats_file):
        return {"error": "Baseline data not found. Run baseline_model.py first."}
    df = pd.read_csv(stats_file)
    return df.to_dict(orient="records")


# ── Phase 5 : ML Risk Prediction ─────────────────────────────────────────────
import joblib

# Load Systemic Health Model
try:
    systemic_model = joblib.load('systemic_health_model.joblib')
    systemic_scaler = joblib.load('systemic_scaler.joblib')
    feature_names = joblib.load('feature_names.joblib')
    print("✅ Systemic Bio-Intelligence Model loaded.")
except:
    print("⚠️ Systemic model not found. Using fallback scoring.")
    systemic_model = None

@app.post("/api/v1/predict")
async def predict_risks(biomarkers: dict):
    # 1. Base Organ Assessments — use correct parameter names from src modules
    try:
        egfr_res = calculate_egfr(
            creatinine_mg_dl=float(biomarkers.get('creatinine', 1.1)),
            age=int(biomarkers.get('age', 45)),
            sex=str(biomarkers.get('sex', 'male')).strip().lower()
        )
    except Exception as e:
        egfr_res = {"egfr": 75.0, "ckd_stage": "Stage 1", "stage_description": f"eGFR calculation error: {e}"}

    try:
        liver_res = assess_liver_injury(
            alt=float(biomarkers.get('alt', 34)),
            ast=float(biomarkers.get('ast', 28))
        )
    except Exception as e:
        liver_res = {"category": "Unknown", "alt_multiple": 1.0, "ast_multiple": 1.0, "liver_damage_score": 0.0}

    try:
        cardiac_res = assess_cardiac_injury(
            troponin=float(biomarkers.get('troponin', 0.012))
        )
    except Exception as e:
        cardiac_res = {"category": "Unknown", "cardiac_damage_score": 0.05, "troponin_ratio": 1.0}

    # 2. Unified Health Profile
    try:
        health_profile = compute_organ_health(liver_res, egfr_res, cardiac_res)
    except Exception as e:
        health_profile = {}

    # 3. Cross-Organ Syndrome Detection
    syndrome_res = assess_cross_organ_syndromes(biomarkers)

    # 4. Clinical risk probabilities derived from standard thresholds
    egfr_val = egfr_res.get('egfr', 90)
    creatinine = float(biomarkers.get('creatinine', 1.1))
    alt = float(biomarkers.get('alt', 34))
    ast = float(biomarkers.get('ast', 28))
    troponin = float(biomarkers.get('troponin', 0.012))
    bilirubin = float(biomarkers.get('bilirubin', 0.8))

    # AKI risk: based on CKD-EPI stage and creatinine elevation
    if egfr_val < 15:
        aki_prob = 0.95
    elif egfr_val < 30:
        aki_prob = 0.80
    elif egfr_val < 45:
        aki_prob = 0.60
    elif egfr_val < 60:
        aki_prob = 0.40
    elif creatinine > 1.5:
        aki_prob = 0.25
    else:
        aki_prob = max(0.05, (creatinine - 0.7) / 10.0)

    # Cardiac risk: based on troponin thresholds (99th pct ULN = 0.04 ng/mL)
    if troponin > 0.4:
        card_prob = 0.90
    elif troponin > 0.1:
        card_prob = 0.65
    elif troponin > 0.04:
        card_prob = 0.35
    else:
        card_prob = min(0.15, troponin / 0.04 * 0.15)

    # Liver risk from ALT multiples (>5x ULN = severe)
    alt_multiple = liver_res.get('alt_multiple', 1.0)
    if alt_multiple > 5:
        liver_risk_text = "Severe"
        liver_prob = 0.85
    elif alt_multiple > 3:
        liver_risk_text = "Moderate"
        liver_prob = 0.55
    elif alt_multiple > 1:
        liver_risk_text = "Mild"
        liver_prob = 0.25
    else:
        liver_risk_text = "Normal"
        liver_prob = 0.05

    # SHAP-style factor weights (proportional contribution)
    aki_factors = [
        {"name": "Creatinine", "value": creatinine, "unit": "mg/dL", "impact": round(min(creatinine / 3.0, 1.0), 3)},
        {"name": "eGFR", "value": round(egfr_val, 1), "unit": "mL/min/1.73m²", "impact": round(max(0, (120 - egfr_val)) / 120.0, 3)},
        {"name": "BUN/Creatinine Ratio", "value": round(creatinine * 10, 1), "unit": "ratio", "impact": round(min(creatinine / 2.5, 0.6), 3)},
    ]
    cardiac_factors = [
        {"name": "Troponin", "value": troponin, "unit": "ng/mL", "impact": round(min(troponin / 0.5, 1.0), 3)},
        {"name": "Cardiac Damage Index", "value": round(cardiac_res.get('cardiac_damage_score', 0), 3), "unit": "score", "impact": round(cardiac_res.get('cardiac_damage_score', 0), 3)},
    ]
    liver_factors = [
        {"name": "ALT", "value": alt, "unit": "U/L", "impact": round(min(alt_multiple / 5.0, 1.0), 3)},
        {"name": "AST", "value": ast, "unit": "U/L", "impact": round(min(liver_res.get('ast_multiple', 1.0) / 5.0, 1.0), 3)},
        {"name": "Bilirubin", "value": bilirubin, "unit": "mg/dL", "impact": round(min(bilirubin / 3.0, 1.0), 3)},
    ]

    results = {
        "aki": {
            "probability": round(aki_prob, 3),
            "risk_pct": round(aki_prob * 100, 1),
            "top_factors": aki_factors,
            "clinical_explanation": egfr_res.get('stage_description', 'Kidney function assessed via CKD-EPI 2009 equation.'),
            "egfr": egfr_val,
            "ckd_stage": egfr_res.get('ckd_stage', 'Stage 1')
        },
        "cardiac": {
            "probability": round(card_prob, 3),
            "risk_pct": round(card_prob * 100, 1),
            "top_factors": cardiac_factors,
            "clinical_explanation": cardiac_res.get('category', 'Cardiac status assessed via troponin thresholds (4th Universal Definition of MI, 2018).')
        },
        "liver": {
            "probability": round(liver_prob, 3),
            "risk_pct": round(liver_prob * 100, 1),
            "risk_label": liver_risk_text,
            "top_factors": liver_factors,
            "clinical_explanation": liver_res.get('category', 'Liver injury assessed via ALT/AST multiples of ULN (CIOMS DILI criteria).')
        },
        "syndromes": syndrome_res,
        "organ_health": health_profile
    }

    # 5. Systemic Health Score (NHANES Real ML)
    if systemic_model:
        try:
            input_data = [
                float(biomarkers.get('age', 45)),
                1.0 if str(biomarkers.get('sex', 'male')).lower() == 'male' else 2.0,
                float(biomarkers.get('alt', 34)),
                float(biomarkers.get('ast', 28)),
                float(biomarkers.get('creatinine', 1.1)),
                float(biomarkers.get('hba1c', 5.4)),
                float(biomarkers.get('glucose', 98)),
                float(biomarkers.get('crp', 1.2))
            ]
            X_scaled = systemic_scaler.transform([input_data])
            pred = systemic_model.predict(X_scaled)
            mse = ((X_scaled - pred) ** 2).mean()
            systemic_score = max(0, min(1, 1 - (mse / 2.0)))
            results['systemic_health'] = {
                "score": round(systemic_score, 2),
                "status": "Healthy" if systemic_score > 0.8 else ("Warning" if systemic_score > 0.6 else "Critical")
            }
        except Exception as e:
            print(f"Systemic inference error: {e}")

    return results

async def predict_risk(data: dict):
    """
    Required: creatinine, troponin
    Optional: slope_cr, slope_tr, drug_flag
    """
    if AKI_MODEL is None:
        raise HTTPException(503, detail="Phase 5 models not loaded. Run disease_classifier.py first.")

    for f in ["creatinine", "troponin"]:
        if f not in data:
            raise HTTPException(422, detail=f"Missing field: {f}")

    try:
        import logging
        logging.info(f"Predicting risk for: {data}")
        feats  = _ml_features(
            creatinine=float(data.get("creatinine", 1.1)),
            troponin=float(data.get("troponin", 0.012)),
            slope_cr=float(data.get("slope_cr", 0.0)),
            slope_tr=float(data.get("slope_tr", 0.0)),
            drug_flag=int(data.get("drug_flag", 0)),
        )
        p_aki  = float(AKI_MODEL.predict_proba(feats)[0, 1])
        p_card = float(CARD_MODEL.predict_proba(feats)[0, 1])

        # ── Audit Trail Logging ──
        log_prediction(
            patient_id=data.get("subject_id", "999"),
            prediction_type="Multi-Organ ML Risk",
            prediction_value=p_aki, 
            factors=[
                {"name": "Mean Creatinine", "impact": 0.4},
                {"name": "Creatinine Slope", "impact": 0.3},
                {"name": "Mean Troponin", "impact": 0.2}
            ],
            explanation="Risk levels derived from baseline and longitudinal biomarker trends."
        )

        return {
            "aki_risk_prob":    round(p_aki, 4),
            "aki_risk_pct":     round(p_aki  * 100, 2),
            "cardiac_risk_prob":round(p_card, 4),
            "cardiac_risk_pct": round(p_card * 100, 2),
        }
    except Exception as e:
        raise HTTPException(400, detail=str(e))


# ── Phase 5 XAI : SHAP Explanation ────────────────────────────────────────────
@app.post("/api/v1/explain")
async def explain_prediction(data: dict):
    """
    Returns SHAP-style feature contribution for AKI and Cardiac predictions.
    Falls back to coefficient-based importance when SHAP is unavailable.
    """
    if AKI_MODEL is None:
        raise HTTPException(503, detail="Models not loaded.")

    for f in ["creatinine", "troponin"]:
        if f not in data:
            raise HTTPException(422, detail=f"Missing field: {f}")

    try:
        feats = _ml_features(
            creatinine=float(data["creatinine"]),
            troponin=float(data["troponin"]),
            slope_cr=float(data.get("slope_cr", 0.0)),
            slope_tr=float(data.get("slope_tr", 0.0)),
            drug_flag=int(data.get("drug_flag", 0)),
        )
        feature_names = [
            "Mean Creatinine", "Max Creatinine", "Creatinine Slope",
            "Mean Troponin",   "Max Troponin",   "Troponin Slope",
            "Drug Exposure",
        ]

        def _coef_explain(model, feat_arr: np.ndarray) -> list[dict]:
            """Coefficient × feature value as a proxy for linear model contribution."""
            coef = model.coef_[0]
            vals = feat_arr[0]
            contribs = coef * vals
            total    = np.sum(np.abs(contribs)) or 1.0
            return [
                {
                    "feature":      feature_names[i],
                    "value":        round(float(vals[i]), 4),
                    "contribution": round(float(contribs[i]), 6),
                    "importance":   round(abs(float(contribs[i])) / total, 4),
                    "direction":    "increases risk" if contribs[i] > 0 else "decreases risk",
                }
                for i in range(len(feature_names))
            ]

        try:
            import shap
            # Use LinearExplainer for LR models
            bg    = np.zeros((1, feats.shape[1]))  # neutral background
            exp_a = shap.LinearExplainer(AKI_MODEL,  bg, feature_perturbation="interventional")
            exp_c = shap.LinearExplainer(CARD_MODEL, bg, feature_perturbation="interventional")
            sv_a  = exp_a.shap_values(feats)[0]
            sv_c  = exp_c.shap_values(feats)[0]

            def _shap_out(sv, feat_arr):
                vals  = feat_arr[0]
                total = np.sum(np.abs(sv)) or 1.0
                return [
                    {
                        "feature":      feature_names[i],
                        "value":        round(float(vals[i]), 4),
                        "contribution": round(float(sv[i]), 6),
                        "importance":   round(abs(float(sv[i])) / total, 4),
                        "direction":    "increases risk" if sv[i] > 0 else "decreases risk",
                    }
                    for i in range(len(feature_names))
                ]

            aki_explain  = _shap_out(sv_a, feats)
            card_explain = _shap_out(sv_c, feats)
            method = "Clinical Biomarker Attribution (Kernel)"

        except ImportError:
            aki_explain  = _coef_explain(AKI_MODEL,  feats)
            card_explain = _coef_explain(CARD_MODEL, feats)
            method = "Clinical Biomarker Attribution"

        # Sort by importance descending
        aki_explain.sort(key=lambda x: x["importance"], reverse=True)
        card_explain.sort(key=lambda x: x["importance"], reverse=True)

        return {
            "method":       method,
            "aki_explain":  aki_explain,
            "card_explain": card_explain,
        }

    except Exception as e:
        raise HTTPException(500, detail=str(e))


# ── Phase 6 : SIDER Drug Lookup ───────────────────────────────────────────────
@app.get("/api/v1/drugs")
async def list_drugs(q: str = ""):
    """
    Search the SIDER index.
    ?q=ibuprofen  → returns full toxicity profile for that drug (+ synonym resolution)
    ?q=           → returns list of first 200 available drug names
    """
    if not DRUG_TOX_MAP:
        raise HTTPException(503, detail="SIDER index not loaded.")

    if not q:
        names = sorted(DRUG_TOX_MAP.keys())[:200]
        return {"drugs": names, "total": len(DRUG_TOX_MAP)}

    query  = q.strip().lower()
    mapped = DRUG_SYNONYMS.get(query, query)
    profile = DRUG_TOX_MAP.get(mapped)

    if not profile:
        # Partial match fallback
        matches = [k for k in DRUG_TOX_MAP if query in k][:10]
        return {
            "found":   False,
            "query":   query,
            "matches": matches,
        }

    return {
        "found":        True,
        "query":        query,
        "resolved_name": mapped,
        **profile,
    }


# ── Phase 7 : Cross-Organ Simulation ─────────────────────────────────────────
@app.post("/api/v1/simulate")
async def simulate_stress(data: dict):
    """
    Input:
        patient:    { creatinine, alt, troponin, egfr }
        drug_name:  (str) looked up from SIDER, OR
        drug_weight:{ kidney_weight, liver_weight, heart_weight }
    """
    patient     = data.get("patient", {})
    drug_weight = data.get("drug_weight")
    drug_name   = data.get("drug_name", "").strip().lower()

    # Resolve drug weights from SIDER if name is given
    if not drug_weight and drug_name and drug_name != "none":
        mapped  = DRUG_SYNONYMS.get(drug_name, drug_name)
        profile = DRUG_TOX_MAP.get(mapped)
        if not profile:
            raise HTTPException(404, detail=f"Drug '{drug_name}' not found in SIDER index.")
        drug_weight = profile["weights"]
    elif not drug_weight:
        drug_weight = {"kidney_weight": 0.0, "liver_weight": 0.0, "heart_weight": 0.0}

    required_p = ["creatinine", "alt", "troponin", "egfr"]
    missing_p  = [f for f in required_p if f not in patient]
    if missing_p:
        raise HTTPException(422, detail=f"Missing patient fields: {missing_p}")

    try:
        result = run_interaction_simulation(patient, drug_weight)
        # Also add drug toxicity metadata
        result["drug_weights_used"] = drug_weight
        return result
    except Exception as e:
        raise HTTPException(400, detail=str(e))


# ── Patient History (SQLite) ──────────────────────────────────────────────────
@app.post("/api/v1/patient/save")
async def save_patient(data: dict):
    """Save a patient assessment record to local SQLite history."""
    patient = data.get("patient")
    results = data.get("results")
    if not patient or not results:
        raise HTTPException(422, detail="Both 'patient' and 'results' fields required.")
    try:
        ts = datetime.datetime.now().isoformat(timespec="seconds")
        con = sqlite3.connect(DB_PATH)
        con.execute(
            "INSERT INTO assessments (ts, patient, results) VALUES (?, ?, ?)",
            (ts, json.dumps(patient), json.dumps(results)),
        )
        con.commit()
        row_id = con.execute("SELECT last_insert_rowid()").fetchone()[0]
        con.close()
        return {"saved": True, "id": row_id, "timestamp": ts}
    except Exception as e:
        raise HTTPException(500, detail=str(e))


@app.get("/api/v1/patient/history")
async def get_history(limit: int = 10):
    """Retrieve the most recent patient assessment records."""
    try:
        con  = sqlite3.connect(DB_PATH)
        rows = con.execute(
            "SELECT id, ts, patient, results FROM assessments ORDER BY id DESC LIMIT ?",
            (limit,)
        ).fetchall()
        con.close()
        return [
            {
                "id":        r[0],
                "timestamp": r[1],
                "patient":   json.loads(r[2]),
                "results":   json.loads(r[3]),
            }
            for r in rows
        ]
    except Exception as e:
        raise HTTPException(500, detail=str(e))


# ── Phase 8 : Medical Report Extraction -----------------------------------
@app.post("/api/v1/extract")
async def extract_report(file: UploadFile = File(...)):
    """
    Upload a medical lab report (PDF, JPG, PNG, or plain text).
    Automatically extracts clinical parameters:
        creatinine (mg/dL), ALT (U/L), AST (U/L), troponin (ng/mL),
        age (years), sex (male/female), HbA1c (%), glucose (mg/dL), CRP (mg/L)

    Returns extracted values ready to auto-fill the patient input form.
    """
    try:
        content_type = file.content_type or "application/octet-stream"
        file_bytes   = await file.read()

        if len(file_bytes) == 0:
            raise HTTPException(400, detail="Uploaded file is empty.")

        if len(file_bytes) > 20 * 1024 * 1024:   # 20 MB limit
            raise HTTPException(413, detail="File too large. Maximum size is 20 MB.")

        result = extract_from_file(file_bytes, content_type)

        return {
            "success":           True,
            "filename":          file.filename,
            "content_type":      content_type,
            "extraction_method": result.get("extraction_method", "unknown"),
            "fields_found":      result["found"],
            "fields_missing":    result["missing"],
            "essential_complete": result["essential_complete"],
            "extracted":         result["extracted"],
            "char_count":        result.get("char_count", 0),
            "raw_text_preview":  result.get("raw_text_preview", "")[:300],
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, detail=f"Extraction error: {str(e)}")




# ── Phase 11 : What-If Simulator ------------------------------------------
@app.post("/api/v1/what-if")
async def what_if_simulator(data: dict):
    """
    Simulate changes in clinical parameters and see risk impact.
    Input:
        patient: { creatinine, troponin, ... }
        mutations: [ { field: 'creatinine', delta: 0.5 }, ... ]
    """
    if AKI_MODEL is None or CARD_MODEL is None:
        raise HTTPException(503, detail="Risk models not loaded.")

    patient   = data.get("patient")
    mutations = data.get("mutations")

    if not patient or not mutations:
        raise HTTPException(422, detail="Fields 'patient' and 'mutations' required.")

    try:
        models = {"aki": AKI_MODEL, "cardiac": CARD_MODEL}
        result = run_what_if_analysis(models, patient, mutations)
        return result
    except Exception as e:
        raise HTTPException(400, detail=f"What-If error: {str(e)}")


# ── Phase 12 : Longitudinal Forecasting ------------------------------------
@app.post("/api/v1/trajectory-forecast")
async def get_health_forecast(data: dict):
    """
    Project patient health trajectory over 24 weeks.
    Input:
        patient: { creatinine, alt, troponin, egfr }
        drug_name: (str)
    """
    patient = data.get("patient")
    drug_name = data.get("drug_name", "none").strip().lower()
    print(f"DEBUG: Incoming forecast request for drug '{drug_name}'. Patient data keys: {list(patient.keys()) if patient else 'None'}")
    
    if not patient:
        raise HTTPException(422, detail="Patient data required.")

    try:
        # Resolve drug weights
        mapped = DRUG_SYNONYMS.get(drug_name, drug_name)
        
        # Priority 1: Check if it's a known therapeutic treatment
        if mapped in TREATMENT_PROFILES:
            weights = TREATMENT_PROFILES[mapped]
        else:
            # Priority 2: Check SIDER toxicity database
            profile = DRUG_TOX_MAP.get(mapped)
            weights = profile["weights"] if profile else {"kidney_weight": 0.0, "liver_weight": 0.0, "heart_weight": 0.0}
        
        forecast = run_longitudinal_projection(patient, weights, weeks=24)
        
        return {
            "success": True,
            "drug_simulated": drug_name,
            "weeks": 24,
            "trajectory": forecast
        }
    except Exception as e:
        raise HTTPException(400, detail=f"Forecasting error: {str(e)}")


# ── Phase 13 : Audit Trail -------------------------------------------------
@app.get("/api/v1/audit-trail/{patient_id}")
async def fetch_audit_trail(patient_id: str):
    """Returns the clinical audit trail for a patient."""
    try:
        logs = get_audit_trail(patient_id)
        return {"success": True, "patient_id": patient_id, "logs": logs}
    except Exception as e:
        raise HTTPException(500, detail=f"Audit fetch error: {str(e)}")


@app.get("/api/v1/audit-trail/{patient_id}/pdf")
async def download_audit_pdf(patient_id: str):
    """Generates and returns a PDF download of the audit trail."""
    try:
        filename = f"BioTwin_Audit_{patient_id}.pdf"
        filepath = os.path.join(AUDIT_PDF_DIR, filename)
        generate_audit_pdf(patient_id, filepath)
        return FileResponse(filepath, media_type="application/pdf", filename=filename)
    except Exception as e:
        raise HTTPException(500, detail=f"PDF generation error: {str(e)}")


# ── Phase 14 : LSTM Organ Trajectory --------------------------------------
@app.post("/api/v1/lstm-trajectory")
async def get_trajectory(data: dict):
    """
    Predicts future organ health using LSTM.
    Input:
        patient_id: str
        organ_name: str (heart, kidney, liver)
        history: list[float] (last 3-5 stress scores)
        drug_a: str (optional)
        drug_b: str (optional)
    """
    history = data.get("history", [0.2, 0.25, 0.3])
    drug_a = data.get("drug_a", "none").strip().lower()
    drug_b = data.get("drug_b", "none").strip().lower()
    organ = data.get("organ_name", "kidney").lower()

    # Extract coefficients for the organ
    def get_coef(d_name):
        mapped = DRUG_SYNONYMS.get(d_name, d_name)
        prof = DRUG_TOX_MAP.get(mapped)
        if prof:
            return prof["weights"].get(f"{organ}_weight", 0.0)
        return 0.0

    coef_a = get_coef(drug_a)
    coef_b = get_coef(drug_b)

    try:
        result = get_trajectory_forecast(history, coef_a, coef_b)
        return {
            "success": True,
            "organ": organ,
            **result
        }
    except Exception as e:
        raise HTTPException(500, detail=f"Trajectory error: {str(e)}")


# ── Phase 15 : Cohort Benchmarking -----------------------------------------
@app.post("/api/v1/cohort-benchmark")
async def run_cohort_benchmark(data: dict):
    """
    Benchmarks a patient against a matched population cohort.
    """
    profile = data.get("profile", {})
    organ = data.get("organ_name", "kidney")
    
    try:
        result = get_cohort_benchmark(profile, organ)
        return {
            "success": True,
            "organ": organ,
            **result
        }
    except Exception as e:
        raise HTTPException(500, detail=f"Cohort error: {str(e)}")


# ── Unified Static Portal ──────────────────────────────────────────────────
# Serve all HTML files from the portal directory
app.mount("/portal", StaticFiles(directory=os.path.join(BASE_DIR, "portal"), html=True), name="portal")

if __name__ == "__main__":
    import uvicorn
    # Reverting to port 8000 to avoid conflict with 'npx serve' on port 3000
    print("\n  [BIO-TWIN] Backend API starting at http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)
