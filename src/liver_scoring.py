"""
liver_scoring.py
================
Implements liver injury categorization using serum ALT (Alanine
Aminotransferase) and AST (Aspartate Aminotransferase) levels relative to
their respective Upper Limits of Normal (ULN).

Clinical Reference:
    • Aithal GP et al. "Case definition and phenotype standardization in
      drug-induced liver injury." Clin Pharmacol Ther. 2011;89(6):806–815.
    • Council for International Organizations of Medical Sciences (CIOMS)
      Working Group on Drug-Induced Liver Injury. Geneva 2011.
    • ULN values: ALT = 40 U/L, AST = 40 U/L (commonly accepted adult ULN).

Note on ULN:
    The Upper Limit of Normal (ULN) represents the 97.5th percentile of
    enzyme levels in a healthy reference population. Elevations expressed as
    multiples of ULN provide a standardised, sex-/lab-independent framework
    for hepatotoxicity grading used in clinical trials (DILI criteria) and
    routine hepatology practice.
"""

from __future__ import annotations

# ── Reference Ranges ──────────────────────────────────────────────────────────
# Widely accepted upper limits of normal for adult serum liver enzymes.
# Source: Clinical chemistry reference intervals; CIOMS DILI guidelines.
ALT_ULN: float = 40.0  # U/L  — Alanine Aminotransferase
AST_ULN: float = 40.0  # U/L  — Aspartate Aminotransferase


def assess_liver_injury(
    alt: float,
    ast: float,
    alt_uln: float = ALT_ULN,
    ast_uln: float = AST_ULN,
) -> dict:
    """
    Categorise hepatic injury severity based on ALT and AST multiples of ULN.

    The function uses the ALT multiple as the primary determinant for injury
    category, consistent with CIOMS DILI convention where ALT is the preferred
    hepatocellular marker.  ULN values are configurable to accommodate
    lab- or sex-specific reference ranges.

    Parameters
    ----------
    alt : float
        Serum Alanine Aminotransferase level in U/L. Must be ≥ 0.
    ast : float
        Serum Aspartate Aminotransferase level in U/L. Must be ≥ 0.
    alt_uln : float, optional
        Upper Limit of Normal for ALT in U/L.
        Defaults to 40 U/L (widely accepted adult reference; CIOMS DILI 2011).
    ast_uln : float, optional
        Upper Limit of Normal for AST in U/L.
        Defaults to 40 U/L (widely accepted adult reference; CIOMS DILI 2011).

    Returns
    -------
    dict
        A JSON-compatible dictionary containing:
        - ``"category"`` (str): Severity label — one of:
          ``"Normal"``, ``"Mild Elevation"``, ``"Moderate Elevation"``,
          ``"Severe Elevation"``.
        - ``"alt_multiple"`` (float): ALT expressed as × ULN, rounded to 2 dp.
        - ``"ast_multiple"`` (float): AST expressed as × ULN, rounded to 2 dp.
        - ``"liver_damage_score"`` (float): 0–1 normalised damage score.
        - ``"alt_u_l"`` (float): Raw ALT input value.
        - ``"ast_u_l"`` (float): Raw AST input value.
        - ``"alt_uln"`` (float): ALT ULN used for this calculation.
        - ``"ast_uln"`` (float): AST ULN used for this calculation.

    Raises
    ------
    ValueError
        If ALT or AST are negative, or ULN values are not positive.
    TypeError
        If any argument is non-numeric.

    Grading Thresholds (CIOMS DILI Convention)
    ------------------------------------------
    | ALT × ULN       | Category            |
    |-----------------|---------------------|
    | ≤ 1×            | Normal              |
    | > 1× and ≤ 3×   | Mild Elevation      |
    | > 3× and ≤ 5×   | Moderate Elevation  |
    | > 5×            | Severe Elevation    |

    Damage Score Formula
    --------------------
    ``damage_score = min(ALT_multiple / 5.0, 1.0)``

    A 5× ULN elevation represents the CIOMS severe hepatocellular injury
    threshold; capping at 1.0 normalises to a [0, 1] risk index for the
    organ health engine.
    """
    # ── Input Validation ──────────────────────────────────────────────────────
    for name, value in [("alt", alt), ("ast", ast), ("alt_uln", alt_uln), ("ast_uln", ast_uln)]:
        if not isinstance(value, (int, float)):
            raise TypeError(
                f"'{name}' must be numeric, got {type(value).__name__}."
            )
    for name, value in [("alt", alt), ("ast", ast)]:
        if value < 0:
            raise ValueError(
                f"'{name}' cannot be negative. Received {name}={value}."
            )
    for name, value in [("alt_uln", alt_uln), ("ast_uln", ast_uln)]:
        if value <= 0:
            raise ValueError(
                f"'{name}' must be a positive reference value. Received {name}={value}."
            )

    # ── Multiples of ULN ──────────────────────────────────────────────────────
    # Expressing enzyme levels as multiples of ULN removes dependency on
    # lab-specific reference ranges and enables standardised cross-site comparison.
    # Source: CIOMS Working Group on Drug-Induced Liver Injury, Geneva 2011.
    alt_multiple = round(alt / alt_uln, 2)
    ast_multiple = round(ast / ast_uln, 2)

    # ── Category Classification ───────────────────────────────────────────────
    # CIOMS DILI grading uses ALT as the primary hepatocellular marker.
    # Thresholds: >5× Severe | >3×–5× Moderate | >1×–3× Mild | ≤1× Normal.
    # Reference: Aithal GP et al., Clin Pharmacol Ther. 2011;89(6):806–815.
    category = _classify_liver_injury(alt_multiple)

    # ── Damage Score (0–1) ────────────────────────────────────────────────────
    # Normalise ALT multiple against the 5× ULN severe threshold → [0, 1] index.
    # This score integrates into the organ health engine's composite risk index.
    damage_score = round(min(alt_multiple / 5.0, 1.0), 4)

    return {
        "category": category,
        "alt_multiple": alt_multiple,
        "ast_multiple": ast_multiple,
        "liver_damage_score": damage_score,
        "alt_u_l": alt,
        "ast_u_l": ast,
        "alt_uln": alt_uln,
        "ast_uln": ast_uln,
    }


def _classify_liver_injury(alt_multiple: float) -> str:
    """
    Map an ALT × ULN value to a liver injury severity category.

    Grading follows the CIOMS Drug-Induced Liver Injury (DILI) convention
    as described in:
        Aithal GP et al. Clin Pharmacol Ther. 2011;89(6):806–815.
        CIOMS Working Group on DILI, Geneva 2011.

    Parameters
    ----------
    alt_multiple : float
        ALT expressed as a multiple of its ULN.

    Returns
    -------
    str
        One of: ``"Normal"``, ``"Mild Elevation"``,
        ``"Moderate Elevation"``, or ``"Severe Elevation"``.
    """
    # ≤ 1× ULN: within normal reference range — no hepatocellular signal
    if alt_multiple <= 1.0:
        return "Normal"
    # > 1× and ≤ 3× ULN: mild elevation — monitor; often transient and benign
    elif alt_multiple <= 3.0:
        return "Mild Elevation"
    # > 3× and ≤ 5× ULN: moderate elevation — clinical investigation warranted
    elif alt_multiple <= 5.0:
        return "Moderate Elevation"
    # > 5× ULN: CIOMS severe hepatocellular injury threshold; prompt action required
    else:
        return "Severe Elevation"
