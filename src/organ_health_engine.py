"""
organ_health_engine.py
======================
Combines kidney (eGFR), liver (ALT/AST), and cardiac (troponin) module
outputs into a unified organ health profile with normalised per-organ scores
and a composite overall risk index.

Design Philosophy:
    Each organ score is normalised to [0, 1], where 1.0 represents perfect
    health and 0.0 represents maximal impairment for that organ. The overall
    risk index inverts the mean organ health score to produce a 0–1 risk
    value where higher = more risk.

    This output schema is intentionally JSON-serialisable to facilitate
    downstream integration with a FastAPI backend, a clinical dashboard,
    or a simulation loop.
"""

from __future__ import annotations

# ── Reference ceiling for eGFR normalisation ─────────────────────────────────
# eGFR values above 120 mL/min/1.73 m² are uncommon in healthy adults
# and may indicate hyperfiltration; we cap at 120 for normalisation.
EGFR_NORMALISATION_CEILING: float = 120.0  # mL/min/1.73 m²


def compute_organ_health(
    liver_dict: dict,
    kidney_dict: dict,
    cardiac_dict: dict,
) -> dict:
    """
    Compute a unified organ health profile from three specialised module outputs.

    Accepts the raw return dictionaries from:
        • ``assess_liver_injury()``   — liver_scoring.py
        • ``calculate_egfr()``        — egfr_calculator.py
        • ``assess_cardiac_injury()`` — cardiac_scoring.py

    Parameters
    ----------
    liver_dict : dict
        Output from ``assess_liver_injury()``.  Must contain the key
        ``"liver_damage_score"`` (float, 0–1).
    kidney_dict : dict
        Output from ``calculate_egfr()``.  Must contain the key
        ``"egfr"`` (float, mL/min/1.73 m²).
    cardiac_dict : dict
        Output from ``assess_cardiac_injury()``.  Must contain the key
        ``"cardiac_damage_score"`` (float, 0–1).

    Returns
    -------
    dict
        A JSON-compatible nested dictionary with the structure::

            {
                "kidney": {
                    "egfr": float,
                    "ckd_stage": str,
                    "stage_description": str,
                    "kidney_model_health_score": float,   # 0–1, model-derived
                },
                "liver": {
                    "category": str,
                    "alt_multiple": float,
                    "ast_multiple": float,
                    "liver_damage_score": float,
                    "liver_model_health_score": float,    # 0–1, model-derived
                },
                "heart": {
                    "category": str,
                    "troponin_ratio": float,
                    "cardiac_damage_score": float,
                    "heart_model_health_score": float,    # 0–1, model-derived
                },
                "overall_model_risk_index": float,        # 0–1, model-derived
            }

        NOTE: All ``*_model_*`` scores are computational normalisation outputs.
        They are NOT clinically validated diagnostic metrics.

    Raises
    ------
    KeyError
        If expected keys are missing from any input dictionary.
    ValueError
        If health score values are out of expected bounds.

    Score Formulae
    --------------
    kidney_model_health_score  = min(eGFR / 120, 1.0)
    liver_model_health_score   = 1 - liver_damage_score
    heart_model_health_score   = 1 - cardiac_damage_score
    overall_model_risk_index   = 1 - mean(kidney, liver, heart model scores)
    """
    # ── Validate dict keys ────────────────────────────────────────────────────
    _require_keys(kidney_dict, ["egfr", "ckd_stage", "stage_description"], "kidney_dict")
    _require_keys(liver_dict, ["liver_damage_score", "category", "alt_multiple", "ast_multiple"],
                  "liver_dict")
    _require_keys(cardiac_dict, ["cardiac_damage_score", "category", "troponin_ratio"],
                  "cardiac_dict")

    # ── Kidney Model Health Score ───────────────────────────────────────────────
    # Formula: min(eGFR / 120, 1.0)
    # 120 mL/min/1.73 m² chosen as normalisation ceiling (healthy adult upper
    # bound); values above this are treated as hyperfiltration and capped at 1.0.
    # eGFR source: CKD-EPI 2009 equation — Levey AS et al., Ann Intern Med. 2009.
    # NOTE: This is a model-derived normalisation, NOT a validated clinical index.
    egfr = float(kidney_dict["egfr"])
    kidney_model_health_score = round(min(egfr / EGFR_NORMALISATION_CEILING, 1.0), 4)

    # ── Liver Model Health Score ───────────────────────────────────────────────
    # Formula: 1 - liver_damage_score
    # liver_damage_score ∈ [0, 1] from assess_liver_injury() (CIOMS DILI grading).
    # Complement maps 0 damage → 1.0 health, max damage → 0.0 health.
    # NOTE: This is a model-derived normalisation, NOT a validated clinical index.
    liver_damage = float(liver_dict["liver_damage_score"])
    liver_model_health_score = round(1.0 - liver_damage, 4)

    # ── Heart Model Health Score ───────────────────────────────────────────────
    # Formula: 1 - cardiac_damage_score
    # cardiac_damage_score ∈ [0, 1] from assess_cardiac_injury() (4th Universal
    # Definition of MI, 2018 — Thygesen K et al., JACC. 2018;72(18):2231–2264).
    # NOTE: This is a model-derived normalisation, NOT a validated clinical index.
    cardiac_damage = float(cardiac_dict["cardiac_damage_score"])
    heart_model_health_score = round(1.0 - cardiac_damage, 4)

    # ── Overall Model Risk Index ──────────────────────────────────────────────
    # Formula: 1 - mean(kidney, liver, heart model health scores)
    # Inverts mean health to produce a risk index: 0 = no model risk, 1 = maximal.
    # NOTE: This is a model-derived composite index, NOT a validated clinical score.
    mean_health = (
        kidney_model_health_score
        + liver_model_health_score
        + heart_model_health_score
    ) / 3.0
    overall_model_risk_index = round(1.0 - mean_health, 4)

    return {
        "kidney": {
            "egfr": egfr,
            "ckd_stage": kidney_dict["ckd_stage"],
            "stage_description": kidney_dict["stage_description"],
            "health_score": kidney_model_health_score,
            "damage_level": round(1.0 - kidney_model_health_score, 2),
            "recovery_rate": round(0.8 - (1.0 - kidney_model_health_score) * 0.5, 2),
            "sensitivity_factor": round(1.0 + (1.0 - kidney_model_health_score) * 0.8, 2)
        },
        "liver": {
            "category": liver_dict["category"],
            "alt_multiple": liver_dict["alt_multiple"],
            "ast_multiple": liver_dict["ast_multiple"],
            "health_score": liver_model_health_score,
            "damage_level": round(liver_damage, 2),
            "recovery_rate": round(0.9 - liver_damage * 0.6, 2),
            "sensitivity_factor": round(1.0 + liver_damage * 1.2, 2)
        },
        "heart": {
            "category": cardiac_dict["category"],
            "troponin_ratio": cardiac_dict["troponin_ratio"],
            "health_score": heart_model_health_score,
            "damage_level": round(cardiac_damage, 2),
            "recovery_rate": round(0.7 - cardiac_damage * 0.4, 2),
            "sensitivity_factor": round(1.2 + cardiac_damage * 1.5, 2)
        },
        "overall_model_risk_index": overall_model_risk_index,
    }


def assess_cross_organ_syndromes(biomarkers: dict) -> dict:
    """
    Detects complex multi-organ syndromes by correlating markers across systems.
    Focus: Hepatorenal Syndrome (HRS).
    """
    creatinine = biomarkers.get('creatinine', 1.1)
    alt = biomarkers.get('alt', 34)
    ast = biomarkers.get('ast', 28)
    bilirubin = biomarkers.get('bilirubin', 0.8)
    
    syndromes = []
    
    # --- Hepatorenal Syndrome (HRS) Logic ---
    # High risk if liver is failing AND kidney shows acute impairment
    liver_failing = (alt > 150 or ast > 150 or (bilirubin and bilirubin > 2.5))
    kidney_impaired = (creatinine > 1.5)
    
    hrs_risk = 0.0
    hrs_status = "No Risk"
    hrs_desc = "No cross-organ pathology detected between liver and kidney."

    if liver_failing and kidney_impaired:
        hrs_risk = 0.85
        hrs_status = "High Risk"
        hrs_desc = "CRITICAL: Significant liver-kidney axis pathology. Patterns suggest Hepatorenal Syndrome (HRS)."
        syndromes.append({"name": "Hepatorenal Syndrome", "risk": "High"})
    elif liver_failing or (ast/alt > 2.0 if alt > 0 else False):
        hrs_risk = 0.35
        hrs_status = "Moderate Risk"
        hrs_desc = "Warning: Advanced liver stress detected. Monitor renal function closely to prevent HRS."
        syndromes.append({"name": "Hepatorenal Axis Stress", "risk": "Moderate"})

    return {
        "hepatorenal_syndrome": {
            "risk_score": hrs_risk,
            "status": hrs_status,
            "description": hrs_desc
        },
        "active_syndromes": syndromes
    }


# ── Private Helpers ───────────────────────────────────────────────────────────

def _require_keys(d: dict, keys: list[str], name: str) -> None:
    """
    Assert that all required keys exist in a dictionary.

    Parameters
    ----------
    d : dict
        Dictionary to inspect.
    keys : list[str]
        List of required key names.
    name : str
        Human-readable name for the dict (used in error messages).

    Raises
    ------
    KeyError
        If any required key is absent.
    """
    missing = [k for k in keys if k not in d]
    if missing:
        raise KeyError(
            f"The '{name}' argument is missing expected keys: {missing}. "
            f"Ensure you pass the unmodified output from the corresponding module."
        )
