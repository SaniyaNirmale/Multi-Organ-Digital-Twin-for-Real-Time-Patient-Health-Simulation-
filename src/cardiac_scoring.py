"""
cardiac_scoring.py
==================
Implements troponin-based myocardial injury detection using the universally
accepted 99th percentile Upper Reference Limit (URL) criterion.

Clinical Reference:
    • Thygesen K, Alpert JS, Jaffe AS, et al.
      "Fourth Universal Definition of Myocardial Infarction (2018)."
      J Am Coll Cardiol. 2018;72(18):2231–2264.
      DOI: 10.1016/j.jacc.2018.08.1038
    • Myocardial injury is defined as at least one cardiac troponin value
      above the 99th percentile URL of a healthy reference population.

Assumed Default:
    Troponin I URL = 0.04 ng/mL
    (Representative value; clinical labs may vary — always verify against
    the assay-specific manufacturer reference range.)
"""

from __future__ import annotations

# ── Default Reference Limit ───────────────────────────────────────────────────
# The 99th percentile URL for cardiac Troponin I.
# Source: Fourth Universal Definition of MI (ESC/ACC/AHA/WHF, 2018).
# Note: High-sensitivity assays may have lower URLs (~0.012–0.016 ng/mL).
DEFAULT_TROPONIN_I_URL: float = 0.04  # ng/mL


def assess_cardiac_injury(troponin: float, url: float = DEFAULT_TROPONIN_I_URL) -> dict:
    """
    Evaluate myocardial injury severity from a cardiac Troponin I measurement.

    Myocardial injury is defined as any troponin value above the 99th
    percentile URL, per the Fourth Universal Definition of MI (2018).
    This function further stratifies injury into two supra-URL tiers based on
    the magnitude of elevation relative to the URL.

    Parameters
    ----------
    troponin : float
        Serum cardiac Troponin I level in ng/mL. Must be ≥ 0.
    url : float, optional
        Assay-specific 99th percentile Upper Reference Limit in ng/mL.
        Defaults to 0.04 ng/mL. Must be > 0.

    Returns
    -------
    dict
        A JSON-compatible dictionary containing:
        - ``"category"`` (str): Injury category label.
        - ``"troponin_ratio"`` (float): troponin / URL, rounded to 4 dp.
        - ``"cardiac_damage_score"`` (float): 0–1 normalised damage score.
        - ``"troponin_ng_ml"`` (float): Raw troponin input value.
        - ``"url_ng_ml"`` (float): URL used for classification.
        - ``"above_url"`` (bool): True if troponin exceeds the 99th pct URL.

    Raises
    ------
    ValueError
        If ``troponin`` is negative or ``url`` is not a positive number.
    TypeError
        If inputs are non-numeric.

    Category Definitions
    --------------------
    ``"Normal"``
        troponin ≤ URL — below the 99th percentile; no myocardial injury
        criterion met.
    ``"Elevated"``
        URL < troponin ≤ 5 × URL — meets the definition of myocardial injury;
        covers non-ischaemic causes (myocarditis, cardiomyopathy, demand
        ischaemia) as well as low-grade acute MI.
    ``"High Acute Injury Risk"``
        troponin > 5 × URL — markedly elevated; high probability of acute
        myocardial infarction or life-threatening myocardial injury.

    Damage Score Formula
    --------------------
    ``damage_score = min(troponin_ratio / 5.0, 1.0)``

    A 5× URL elevation is used as the normalisation ceiling, consistent with
    the liver scoring module, providing a [0, 1] scale for the organ health
    engine composite index.
    """
    # ── Input Validation ──────────────────────────────────────────────────────
    if not isinstance(troponin, (int, float)):
        raise TypeError(
            f"'troponin' must be numeric, got {type(troponin).__name__}."
        )
    if troponin < 0:
        raise ValueError(
            f"Troponin level cannot be negative. Received troponin={troponin}."
        )

    if not isinstance(url, (int, float)):
        raise TypeError(
            f"'url' must be numeric, got {type(url).__name__}."
        )
    if url <= 0:
        raise ValueError(
            f"URL (99th percentile upper reference limit) must be positive. "
            f"Received url={url}."
        )

    # ── Troponin Ratio ──────────────────────────────────────────────────────
    # Expressing troponin as multiples of the URL provides an assay-independent
    # index of injury magnitude (analogous to ALT × ULN for liver injury).
    # URL is the 99th-percentile upper reference limit; configurable per assay.
    # Reference: Thygesen K et al., J Am Coll Cardiol. 2018;72(18):2231–2264.
    troponin_ratio = round(troponin / url, 4)

    # ── Category Classification ───────────────────────────────────────────────
    # 4th Universal Definition of MI (2018): myocardial injury is defined as
    # at least one troponin value above the 99th percentile URL.  Stratification
    # into Elevated vs. High Acute Injury Risk uses a 5× URL boundary.
    above_url = troponin > url
    category = _classify_cardiac_injury(troponin_ratio)

    # ── Damage Score (0–1) ────────────────────────────────────────────────────
    # Normalise troponin_ratio against a 5× URL ceiling → [0, 1] risk index.
    # Consistent with liver_scoring.py normalisation; integrates into the
    # organ health engine composite index.
    damage_score = round(min(troponin_ratio / 5.0, 1.0), 4)

    return {
        "category": category,
        "troponin_ratio": troponin_ratio,
        "cardiac_damage_score": damage_score,
        "troponin_ng_ml": troponin,
        "url_ng_ml": url,
        "above_url": above_url,
    }


def _classify_cardiac_injury(troponin_ratio: float) -> str:
    """
    Map a troponin-to-URL ratio to a myocardial injury category.

    Parameters
    ----------
    troponin_ratio : float
        Troponin level expressed as a multiple of the 99th percentile URL.

    Returns
    -------
    str
        One of: ``"Normal"``, ``"Elevated"``, or ``"High Acute Injury Risk"``.
    """
    # ≤ 1× URL: below the 99th percentile — no myocardial injury by universal definition
    if troponin_ratio <= 1.0:
        return "Normal"
    # > 1× and ≤ 5× URL: myocardial injury criterion met; further clinical workup required
    elif troponin_ratio <= 5.0:
        return "Elevated"
    # > 5× URL: markedly elevated; high probability of acute MI or severe injury
    else:
        return "High Acute Injury Risk"
