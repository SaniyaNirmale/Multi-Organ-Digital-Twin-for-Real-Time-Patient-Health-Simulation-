"""
egfr_calculator.py
==================
Implements the CKD-EPI 2009 Creatinine Equation (adult formula) for estimating
Glomerular Filtration Rate (eGFR) without race correction.

Clinical Reference:
    Levey AS, Stevens LA, Schmid CH, et al.
    "A New Equation to Estimate Glomerular Filtration Rate."
    Ann Intern Med. 2009;150(9):604–612.
    DOI: 10.7326/0003-4819-150-9-200905050-00006

Note:
    Race correction has been intentionally excluded per updated 2021 NKF/ASN
    Task Force recommendations.
"""

from __future__ import annotations


def calculate_egfr(creatinine_mg_dl: float, age: int, sex: str) -> dict:
    """
    Estimate the glomerular filtration rate (eGFR) using the CKD-EPI 2009
    Creatinine Equation and classify the result by CKD stage.

    Parameters
    ----------
    creatinine_mg_dl : float
        Serum creatinine level in mg/dL. Must be > 0.
    age : int
        Patient age in years. Must be ≥ 18 (equation validated for adults only).
    sex : str
        Biological sex of the patient. Accepted values: ``"male"`` or ``"female"``
        (case-insensitive).

    Returns
    -------
    dict
        A JSON-compatible dictionary containing:
        - ``"egfr"`` (float): Estimated GFR rounded to 2 decimal places.
        - ``"ckd_stage"`` (str): CKD stage classification.
        - ``"stage_description"`` (str): Brief clinical description of the stage.
        - ``"input_summary"`` (dict): Echo of validated input parameters.

    Raises
    ------
    ValueError
        If any input fails validation (age < 18, creatinine ≤ 0, invalid sex).
    TypeError
        If inputs are of the wrong type.

    Clinical Reference
    ------------------
    CKD stages per KDIGO 2012 Clinical Practice Guideline:
        Stage 1  : eGFR ≥ 90   (Normal or high)
        Stage 2  : eGFR 60–89  (Mildly decreased)
        Stage 3a : eGFR 45–59  (Mildly to moderately decreased)
        Stage 3b : eGFR 30–44  (Moderately to severely decreased)
        Stage 4  : eGFR 15–29  (Severely decreased)
        Stage 5  : eGFR < 15   (Kidney failure)
    """
    # ── Input Validation ──────────────────────────────────────────────────────
    if not isinstance(age, int):
        raise TypeError(f"'age' must be an integer, got {type(age).__name__}.")
    if age < 18:
        raise ValueError(
            f"CKD-EPI 2009 is validated only for adults (age ≥ 18). "
            f"Received age={age}."
        )

    if not isinstance(creatinine_mg_dl, (int, float)):
        raise TypeError(
            f"'creatinine_mg_dl' must be numeric, got {type(creatinine_mg_dl).__name__}."
        )
    if creatinine_mg_dl <= 0:
        raise ValueError(
            f"Serum creatinine must be a positive value. "
            f"Received creatinine={creatinine_mg_dl}."
        )

    if not isinstance(sex, str):
        raise TypeError(f"'sex' must be a string, got {type(sex).__name__}.")
    sex_lower = sex.strip().lower()
    if sex_lower not in {"male", "female"}:
        raise ValueError(
            f"'sex' must be 'male' or 'female'. Received '{sex}'."
        )

    # ── CKD-EPI 2009 Equation ─────────────────────────────────────────────────
    # Reference: Levey et al., Ann Intern Med. 2009
    # General form: eGFR = A × (Scr / κ)^α × (0.993)^Age
    # where κ and α differ by sex and Scr relative to κ.

    scr = creatinine_mg_dl

    if sex_lower == "female":
        # Female: κ = 0.7; leading coefficient = 144
        kappa = 0.7
        A = 144  # sex-specific coefficient
        if scr <= kappa:
            # Low creatinine arm: exponent = -0.329
            alpha = -0.329
        else:
            # High creatinine arm: exponent = -1.209
            alpha = -1.209
    else:
        # Male: κ = 0.9; leading coefficient = 141
        kappa = 0.9
        A = 141  # sex-specific coefficient
        if scr <= kappa:
            # Low creatinine arm: exponent = -0.411
            alpha = -0.411
        else:
            # High creatinine arm: exponent = -1.209
            alpha = -1.209

    # Core CKD-EPI 2009 calculation — race coefficient intentionally omitted.
    # Reference: Levey AS et al., Ann Intern Med. 2009;150(9):604–612.
    # Race-correction removal: NKF/ASN Task Force, JASN. 2021;32(10):2994–3015.
    egfr_raw = A * ((scr / kappa) ** alpha) * (0.993 ** age)
    egfr = round(egfr_raw, 2)

    # CKD stage per KDIGO 2012 Clinical Practice Guideline for CKD evaluation.
    stage, description = _classify_ckd_stage(egfr)

    return {
        "egfr": egfr,
        "ckd_stage": stage,
        "stage_description": description,
        "input_summary": {
            "creatinine_mg_dl": creatinine_mg_dl,
            "age": age,
            "sex": sex_lower,
        },
    }


def _classify_ckd_stage(egfr: float) -> tuple[str, str]:
    """
    Classify eGFR value into a CKD stage per KDIGO 2012 guidelines.

    Parameters
    ----------
    egfr : float
        Estimated GFR in mL/min/1.73 m².

    Returns
    -------
    tuple[str, str]
        A (stage_label, description) tuple.
    """
    if egfr >= 90:
        return "Stage 1", "Normal or high kidney function (eGFR ≥ 90)"
    elif egfr >= 60:
        return "Stage 2", "Mildly decreased kidney function (eGFR 60–89)"
    elif egfr >= 45:
        return "Stage 3a", "Mildly to moderately decreased kidney function (eGFR 45–59)"
    elif egfr >= 30:
        return "Stage 3b", "Moderately to severely decreased kidney function (eGFR 30–44)"
    elif egfr >= 15:
        return "Stage 4", "Severely decreased kidney function (eGFR 15–29)"
    else:
        return "Stage 5", "Kidney failure – eGFR < 15"
