"""
disease_classifier.py
=====================
Phase 5 — Clinically-Grounded Disease Classification
Digital Human Twin | Multi-Organ Health Simulation

This module derives clinical labels (AKI, Cardiac Event) from sequential
MIMIC-III digital twin trajectories using rule-based definitions:

KDIGO AKI (Kidney):
    AKI = 1 if (Current SCr - Baseline SCr) >= 0.3 mg/dL
    OR (Current SCr / Baseline SCr) >= 1.5x.

4th Universal Definition of MI (Heart):
    Cardiac Event = 1 if (Troponin > 99th URL [0.04 ng/mL])
    AND (Troponin Slope > 0).

Output:
    - Trained Logistic Regression models (joblib format)
    - ROC Curves (png)
    - Classification Performance Reports

Usage:
    python disease_classifier.py

Dependencies:
    pandas, numpy, matplotlib, seaborn, scikit-learn, joblib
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

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIMIC_OUT_DIR   = os.path.join(BASE_DIR, "mimic_outputs")
CLASSIFIER_DIR  = os.path.join(BASE_DIR, "classifier_outputs")

os.makedirs(CLASSIFIER_DIR, exist_ok=True)

# Data paths
SEQ_PKL         = os.path.join(MIMIC_OUT_DIR, "sequence_dataset.pkl")
SEQ_META_CSV    = os.path.join(MIMIC_OUT_DIR, "sequence_metadata.csv")

# Clinical Thresholds (Rules)
AKI_KDIGO_DELTA     = 0.3     # Absolute increase (mg/dL)
AKI_KDIGO_RATIO     = 1.5     # Relative increase (fold from baseline)
TROPONIN_99URL_NGML = 0.04    # 99th percentile URL (ng/mL) for Cardiac Event

# Feature and Model lists
BIOMARKERS = ["Creatinine", "Troponin"]
X_FEATURES = [
    "mean_creatinine", "max_creatinine", "creatinine_slope",
    "mean_troponin", "max_troponin", "troponin_slope",
    "drug_exposure_flag",
]
TARGETS = ["AKI_Label", "Cardiac_Event_Label"]

# Column indices in the sequence array (from mimic_time_series_builder.py)
CREAT_IDX  = 0
TROPON_IDX = 1


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 | Load and Transform Sequential Data
# ─────────────────────────────────────────────────────────────────────────────

def load_and_preprocess() -> pd.DataFrame:
    """
    Load sequence_dataset.pkl and transform sequences into a flat feature matrix.
    Derive clinical labels (AKI, Cardiac Event) based on point-by-point trajectories.
    """
    if not os.path.exists(SEQ_PKL):
        print(f"ERROR: No sequence dataset found at:\n  {SEQ_PKL}", file=sys.stderr)
        sys.exit(1)

    print(f"  Loading sequences from: {SEQ_PKL}")
    with open(SEQ_PKL, "rb") as fh:
        sequences: list[dict[str, Any]] = pickle.load(fh)

    if not sequences:
        print("ERROR: Loaded sequence list is empty. Run Phase 4 first.", file=sys.stderr)
        sys.exit(1)

    rows = []
    for s in sequences:
        seq_arr = s["sequence"]      # shape (L, 2)
        flag    = s["drug_exposure_flag"]

        # --- Extent features (Creatinine) ---
        creat_vals = seq_arr[:, CREAT_IDX]
        valid_creat = creat_vals[~np.isnan(creat_vals)]
        
        m_cr    = np.nanmean(creat_vals) if len(valid_creat) > 0 else 0
        max_cr  = np.nanmax(creat_vals)  if len(valid_creat) > 0 else 0
        
        # Slope logic (last valid - first valid)
        slp_cr  = 0
        if len(valid_creat) >= 2:
            slp_cr = valid_creat[-1] - valid_creat[0]

        # --- Extent features (Troponin) ---
        trop_vals = seq_arr[:, TROPON_IDX]
        valid_trop = trop_vals[~np.isnan(trop_vals)]
        
        m_tr    = np.nanmean(trop_vals) if len(valid_trop) > 0 else 0
        max_tr  = np.nanmax(trop_vals)  if len(valid_trop) > 0 else 0
        
        slp_tr = 0
        if len(valid_trop) >= 2:
            slp_tr = valid_trop[-1] - valid_trop[0]

        # ─────────────────────────────────────────────────────────────
        # STEP 2 | Label Engineering (Rule-Based)
        # ─────────────────────────────────────────────────────────────
        
        # 2a. AKI Label (KDIGO Definition)
        aki_label = 0
        if len(valid_creat) >= 2:
            scr_base = valid_creat[0]
            scr_max  = np.max(valid_creat)
            delta    = scr_max - scr_base
            ratio    = scr_max / scr_base if scr_base > 0 else 1.0
            
            if (delta >= AKI_KDIGO_DELTA) or (ratio >= AKI_KDIGO_RATIO):
                aki_label = 1

        # 2b. Cardiac Event Label (4th Universal Def. of MI)
        cardiac_label = 0
        if len(valid_trop) >= 1:
            trop_max = np.max(valid_trop)
            # Must exceed URL AND show a rise (positive slope)
            if (trop_max > TROPONIN_99URL_NGML) and (slp_tr > 0):
                cardiac_label = 1

        # 3c. Store flattened record
        rows.append({
            "subject_id":         s["subject_id"],
            "hadm_id":            s["hadm_id"],
            "mean_creatinine":    m_cr,
            "max_creatinine":     max_cr,
            "creatinine_slope":   slp_cr,
            "mean_troponin":      m_tr,
            "max_troponin":       max_tr,
            "troponin_slope":     slp_tr,
            "drug_exposure_flag": flag,
            "AKI_Label":          aki_label,
            "Cardiac_Event_Label": cardiac_label
        })

    df = pd.DataFrame(rows)
    print(f"  Processed {len(df):,} sequences into feature matrix.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 & 4 | Training Logic
# ─────────────────────────────────────────────────────────────────────────────

def train_and_evaluate(df: pd.DataFrame, target: str) -> None:
    """Train a Logistic Regression model for a specific clinical label."""
    print(f"\n{'─'*60}")
    print(f"  TARGET: {target.replace('_Label', '').upper()}")
    print(f"{'─'*60}")

    # Check class balance
    counts = df[target].value_counts().sort_index()
    print(f"  Class Balance: {counts.to_dict()}")
    
    if len(counts) < 2:
        print(f"  [SKIPPING] Target '{target}' only has one class in the data.")
        return

    # Split
    X = df[X_FEATURES]
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Train (interpretability prioritized)
    model = LogisticRegression(
        solver='liblinear',
        class_weight='balanced',
        random_state=42
    )
    model.fit(X_train, y_train)

    # Predictions
    y_pred    = model.predict(X_test)
    y_probs   = model.predict_proba(X_test)[:, 1]

    # Metrics
    mauc  = roc_auc_score(y_test, y_probs)
    acc   = accuracy_score(y_test, y_pred)
    sens  = recall_score(y_test, y_pred) # Sensitivity is Recall
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    spec  = tn / (tn + fp) if (tn + fp) > 0 else 0

    print(f"  Performance Results (Test Set):")
    print(f"    AUC         : {mauc:.4f}")
    print(f"    Accuracy    : {acc:.4f}")
    print(f"    Sensitivity : {sens:.4f}")
    print(f"    Specificity : {spec:.4f}")

    # Save Model
    model_name = target.replace('_Label', '').lower() + "_model.pkl"
    model_path = os.path.join(CLASSIFIER_DIR, model_name)
    joblib.dump(model, model_path)
    print(f"  Saved model → {model_path}")

    # Plot ROC
    plot_roc(y_test, y_probs, target, mauc)


def plot_roc(y_test: pd.Series, y_probs: np.ndarray, target: str, mauc: float) -> None:
    """Generate and save the ROC plot."""
    fpr, tpr, _ = roc_curve(y_test, y_probs)
    
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='#2c3e50', lw=2, label=f'ROC (AUC = {mauc:.3f})')
    plt.plot([0, 1], [0, 1], color='#bdc3c7', lw=1.5, ls='--')
    
    title = target.replace('_Label', '').replace('_', ' ')
    plt.title(f"{title} | ROC Curve")
    plt.xlabel('False Positive Rate (1 - Specificity)')
    plt.ylabel('True Positive Rate (Sensitivity)')
    plt.legend(loc='lower right', frameon=False)
    plt.grid(alpha=0.2)
    
    plot_name = "roc_" + target.replace('_Label', '').lower() + ".png"
    plot_path = os.path.join(CLASSIFIER_DIR, plot_name)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=120)
    plt.close()
    print(f"  Saved plot  → {plot_path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def _header(txt: str) -> None:
    print(f"\n{'═'*68}")
    print(f"  {txt}")
    print(f"{'═'*68}")

def main() -> None:
    _header("Phase 5 | Clinically-Grounded Disease Classification Pipeline")

    # Step 1: Data / Features / Labels
    df = load_and_preprocess()

    # Step 3-5: Train & Evaluate AKI and Cardiac Models
    for target in TARGETS:
        train_and_evaluate(df, target)

    _header("Final Statistics Summary")
    print(f"  Total sequences processed     : {len(df)}")
    print(f"  Features used for models      : {len(X_FEATURES)}")
    print(f"  Clinical Logic applied        : KDIGO, 4th UD MI")
    
    print("\n  Outputs stored in:")
    print(f"  {CLASSIFIER_DIR}")
    print("\n" + "═"*68 + "\n")

if __name__ == "__main__":
    main()
