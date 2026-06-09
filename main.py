"""
main.py
=======
Entry point for the Digital Human Twin — Multi-Organ Health Simulation.

This script demonstrates the end-to-end clinical logic pipeline using a
representative patient scenario (no ML, no external APIs, pure deterministic
computation):

    Patient Profile
    ---------------
    • Serum Creatinine : 1.3  mg/dL
    • Age              : 55   years
    • Sex              : male
    • ALT              : 85   U/L
    • AST              : 70   U/L
    • Troponin I       : 0.08 ng/mL  (URL = 0.04 ng/mL)

Run
---
    python main.py

Integration Note
----------------
All module functions return JSON-serialisable dicts.  For FastAPI integration,
wrap each function in an endpoint and deserialise request body into typed
Pydantic models.  Example::

    @app.post("/organ-health")
    def organ_health_endpoint(payload: OrganHealthRequest) -> dict:
        ...
        return compute_organ_health(liver, kidney, cardiac)
"""

import json
import sys

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

from src.egfr_calculator import calculate_egfr
from src.liver_scoring import assess_liver_injury
from src.cardiac_scoring import assess_cardiac_injury
from src.organ_health_engine import compute_organ_health


# ─────────────────────────────────────────────────────────────────────────────
# Demo Patient Values
# ─────────────────────────────────────────────────────────────────────────────
PATIENT = {
    # Kidney biomarker
    "creatinine_mg_dl": 1.3,   # Mildly elevated for a male patient
    "age": 55,
    "sex": "male",
    # Liver biomarkers
    "alt_u_l": 85.0,           # Above ULN (40 U/L) → 2.12× → Mild Elevation (1–3× ULN)
    "ast_u_l": 70.0,           # Above ULN (40 U/L) → 1.75× → mild elevation
    # Cardiac biomarker
    "troponin_ng_ml": 0.08,    # 2× default URL (0.04 ng/mL) → Elevated category
}


def _section(title: str) -> None:
    """Print a formatted section header to stdout."""
    bar = "═" * 60
    print(f"\n{bar}")
    print(f"  {title}")
    print(bar)


def run_simulation() -> dict:
    """
    Execute the full organ health simulation for the demo patient.

    Returns
    -------
    dict
        The complete organ health profile as returned by
        ``compute_organ_health()``.
    """
    _section("DIGITAL HUMAN TWIN — Organ Health Simulation")
    print(f"\n  Patient: {PATIENT['age']}-year-old {PATIENT['sex']}")
    print(f"  Creatinine : {PATIENT['creatinine_mg_dl']} mg/dL")
    print(f"  ALT        : {PATIENT['alt_u_l']} U/L")
    print(f"  AST        : {PATIENT['ast_u_l']} U/L")
    print(f"  Troponin I : {PATIENT['troponin_ng_ml']} ng/mL")

    # ── Step 1: Kidney — CKD-EPI 2009 eGFR ───────────────────────────────────
    _section("MODULE 1 │ Kidney — CKD-EPI 2009 eGFR")
    kidney_result = calculate_egfr(
        creatinine_mg_dl=PATIENT["creatinine_mg_dl"],
        age=PATIENT["age"],
        sex=PATIENT["sex"],
    )
    _pretty_print(kidney_result)

    # ── Step 2: Liver — ALT / AST ULN Assessment ─────────────────────────────
    _section("MODULE 2 │ Liver — ALT / AST Injury Assessment")
    liver_result = assess_liver_injury(
        alt=PATIENT["alt_u_l"],
        ast=PATIENT["ast_u_l"],
    )
    _pretty_print(liver_result)

    # ── Step 3: Heart — Troponin I Cardiac Injury ─────────────────────────────
    _section("MODULE 3 │ Heart — Troponin I Cardiac Injury")
    cardiac_result = assess_cardiac_injury(
        troponin=PATIENT["troponin_ng_ml"],
        # url uses default 0.04 ng/mL; can be overridden per assay
    )
    _pretty_print(cardiac_result)

    # ── Step 4: Organ Health Engine — Composite Profile ───────────────────────
    _section("MODULE 4 │ Organ Health Engine — Composite Profile")
    health_profile = compute_organ_health(
        liver_dict=liver_result,
        kidney_dict=kidney_result,
        cardiac_dict=cardiac_result,
    )
    _pretty_print(health_profile)

    # ── Step 5: Clinical Interpretation Summary ───────────────────────────────
    _section("CLINICAL INTERPRETATION SUMMARY")
    _print_summary(health_profile)

    return health_profile


def _pretty_print(data: dict, indent: int = 2) -> None:
    """Dump a dictionary as indented JSON to stdout."""
    print(json.dumps(data, indent=indent))


def _print_summary(profile: dict) -> None:
    """Print a human-readable clinical risk narrative."""
    k = profile["kidney"]
    l = profile["liver"]
    h = profile["heart"]
    risk = profile["overall_model_risk_index"]

    print(f"\n  {'Organ':<12} {'Model Health Score':>20}  {'Status / Finding'}")
    print(f"  {'-'*12}  {'-'*18}  {'-'*30}")
    print(f"  {'Kidney':<12} {k['health_score']:>18.2%}  "
          f"{k['ckd_stage']} — {k['stage_description']}")
    print(f"  {'Liver':<12} {l['health_score']:>18.2%}  "
          f"{l['category']} (ALT {l['alt_multiple']}× ULN)")
    print(f"  {'Heart':<12} {h['health_score']:>18.2%}  "
          f"{h['category']} (Troponin ratio {h['troponin_ratio']}×)")

    print(f"\n  {'Overall Model Risk Index':.<35} {risk:.4f}  ({risk:.2%})")
    print(f"  {'[Model-derived; not a validated clinical score]':.<35}")

    # Simple narrative risk tier
    if risk < 0.20:
        tier = "LOW RISK — routine monitoring recommended"
    elif risk < 0.50:
        tier = "MODERATE RISK — clinical review warranted"
    else:
        tier = "HIGH RISK — urgent clinical assessment required"
    print(f"  {'Risk Tier':.<35} {tier}")
    print()


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_simulation()
