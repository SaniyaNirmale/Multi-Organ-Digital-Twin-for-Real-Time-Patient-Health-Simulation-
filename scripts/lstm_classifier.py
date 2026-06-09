"""
lstm_classifier.py
==================
Phase 5B — Bidirectional LSTM Disease Classifier
Digital Human Twin | Multi-Organ Health Simulation

Trains two BiLSTM models — one for AKI, one for Cardiac Events — on the
same MIMIC-III 3-step clinical sequences used by disease_classifier.py.

The LSTM approach treats each patient admission as a temporal sequence:
    Input  : (batch, timesteps=3, features=2)  [Creatinine, Troponin per step]
    Aux    : drug_exposure_flag (concatenated with LSTM hidden state)
    Output : Binary risk probability per label

Labels are assigned using the same KDIGO / 4th UD MI rules as the LR model,
ensuring a fair apples-to-apples comparison.

Generates:
    - Trained model weights      : lstm_outputs/aki_lstm.pt
                                   lstm_outputs/cardiac_lstm.pt
    - ROC comparison plot        : lstm_outputs/roc_comparison.png
    - Full metrics JSON          : lstm_outputs/metrics_comparison.json
    - Console comparison table   : printed to stdout

Clinical References (same as disease_classifier.py):
    AKI   : KDIGO 2012 Clinical Practice Guideline for Acute Kidney Injury.
    Cardiac: Thygesen K et al., J Am Coll Cardiol. 2018;72(18):2231-2264.

Usage:
    python lstm_classifier.py

Dependencies:
    torch, numpy, pandas, scikit-learn, matplotlib, joblib
"""

from __future__ import annotations

import os
import sys
import json
import pickle
import warnings
from typing import Any

# Windows UTF-8 fix
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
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
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, auc, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
torch.manual_seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIMIC_OUT_DIR  = os.path.join(BASE_DIR, "mimic_outputs")
CLASSIFIER_DIR = os.path.join(BASE_DIR, "classifier_outputs")   # LR models (for comparison)
LSTM_OUT_DIR   = os.path.join(BASE_DIR, "lstm_outputs")

os.makedirs(LSTM_OUT_DIR, exist_ok=True)

SEQ_PKL = os.path.join(MIMIC_OUT_DIR, "sequence_dataset.pkl")

# Clinical Thresholds — identical to disease_classifier.py for fair comparison
AKI_KDIGO_DELTA     = 0.3      # mg/dL absolute rise
AKI_KDIGO_RATIO     = 1.5      # relative fold-rise
TROPONIN_99URL_NGML = 0.04     # ng/mL, 99th percentile URL

# Feature indices in the sequence array
CREAT_IDX  = 0
TROPON_IDX = 1

# LSTM Hyperparameters
LSTM_HIDDEN   = 64     # hidden units per direction
LSTM_LAYERS   = 2      # stacked BiLSTM layers
DROPOUT       = 0.3    # dropout between LSTM layers
EPOCHS        = 60     # training epochs
BATCH_SIZE    = 32
LR            = 1e-3   # Adam learning rate
WEIGHT_DECAY  = 1e-4   # L2 regularizer

DEVICE = torch.device("cpu")   # CPU-safe; no CUDA required


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 | Load & Prepare Sequences
# ─────────────────────────────────────────────────────────────────────────────

def load_sequences() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load MIMIC-III sequences and build:
        X_seq  : (N, T, 2)  — raw creatinine/troponin time series
        X_aux  : (N, 1)     — drug exposure flag
        y_aki  : (N,)       — KDIGO AKI binary label
        y_card : (N,)       — 4th UD MI Cardiac Event binary label

    Sequences with ALL-NaN steps for a biomarker are zero-padded.
    """
    if not os.path.exists(SEQ_PKL):
        print(f"ERROR: Sequence file not found:\n  {SEQ_PKL}", file=sys.stderr)
        sys.exit(1)

    with open(SEQ_PKL, "rb") as fh:
        sequences: list[dict[str, Any]] = pickle.load(fh)

    print(f"  Loaded {len(sequences):,} sequences from MIMIC-III.")

    # Determine max sequence length (for padding)
    T_max = max(s["sequence"].shape[0] for s in sequences)
    print(f"  Max sequence length (T) : {T_max}")
    print(f"  Features per step       : 2  [Creatinine, Troponin]")

    X_seq_list, X_aux_list, y_aki_list, y_card_list = [], [], [], []

    for s in sequences:
        seq = s["sequence"]          # (T, 2) — may contain NaN
        T   = seq.shape[0]
        flag = float(s["drug_exposure_flag"])

        # ── NaN imputation: forward-fill then zero-fill ───────────────────
        seq_filled = _ffill_nanpad(seq, T_max)

        # ── AKI label (KDIGO) ─────────────────────────────────────────────
        creat_vals  = seq[:, CREAT_IDX]
        valid_creat = creat_vals[~np.isnan(creat_vals)]
        aki = 0
        if len(valid_creat) >= 2:
            scr_base = valid_creat[0]
            scr_max  = np.max(valid_creat)
            if ((scr_max - scr_base) >= AKI_KDIGO_DELTA or
                    (scr_max / scr_base if scr_base > 0 else 1.0) >= AKI_KDIGO_RATIO):
                aki = 1

        # ── Cardiac label (4th UD MI) ─────────────────────────────────────
        trop_vals  = seq[:, TROPON_IDX]
        valid_trop = trop_vals[~np.isnan(trop_vals)]
        card = 0
        if len(valid_trop) >= 1:
            slp_tr = (valid_trop[-1] - valid_trop[0]) if len(valid_trop) >= 2 else 0
            if (np.max(valid_trop) > TROPONIN_99URL_NGML) and (slp_tr > 0):
                card = 1

        X_seq_list.append(seq_filled)      # (T_max, 2)
        X_aux_list.append([flag])
        y_aki_list.append(aki)
        y_card_list.append(card)

    X_seq  = np.array(X_seq_list, dtype=np.float32)   # (N, T_max, 2)
    X_aux  = np.array(X_aux_list, dtype=np.float32)   # (N, 1)
    y_aki  = np.array(y_aki_list,  dtype=np.int64)
    y_card = np.array(y_card_list, dtype=np.int64)

    print(f"  X_seq shape             : {X_seq.shape}")
    print(f"  AKI prevalence          : {y_aki.mean()*100:.1f}%")
    print(f"  Cardiac prevalence      : {y_card.mean()*100:.1f}%")

    return X_seq, X_aux, y_aki, y_card


def _ffill_nanpad(seq: np.ndarray, T_max: int) -> np.ndarray:
    """Forward-fill NaN values within the sequence, then zero-pad to T_max."""
    out = np.zeros((T_max, seq.shape[1]), dtype=np.float32)
    filled = seq.copy().astype(np.float32)

    # Forward-fill per column
    for col in range(filled.shape[1]):
        last_valid = 0.0
        for t in range(filled.shape[0]):
            if np.isnan(filled[t, col]):
                filled[t, col] = last_valid
            else:
                last_valid = filled[t, col]

    T = filled.shape[0]
    out[:T, :] = filled     # remaining rows stay zero (zero-padding)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 | PyTorch Dataset
# ─────────────────────────────────────────────────────────────────────────────

class ClinicalSequenceDataset(Dataset):
    """Wraps (X_seq, X_aux, y) tensors for DataLoader."""

    def __init__(self, X_seq: np.ndarray, X_aux: np.ndarray, y: np.ndarray):
        self.X_seq = torch.tensor(X_seq, dtype=torch.float32)
        self.X_aux = torch.tensor(X_aux, dtype=torch.float32)
        self.y     = torch.tensor(y,     dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X_seq[idx], self.X_aux[idx], self.y[idx]


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 | BiLSTM Architecture
# ─────────────────────────────────────────────────────────────────────────────

class BiLSTMClassifier(nn.Module):
    """
    Bidirectional LSTM with auxiliary drug exposure feature.

    Architecture:
        Input     : (batch, T, 2)  — creatinine & troponin sequence
        BiLSTM    : hidden=64, layers=2, dropout=0.3
        Concat    : last hidden state (128-dim) + drug_flag (1-dim) = 129-dim
        FC head   : 129 → 64 → 2  (binary classification)

    The bidirectional design allows the model to learn patterns from both
    the onset (forward pass) and the peak/resolution (backward pass) of
    biomarker trajectories, which is clinically meaningful for AKI staging
    and troponin rise-and-fall patterns.
    """

    def __init__(
        self,
        input_size: int = 2,
        hidden_size: int = LSTM_HIDDEN,
        num_layers: int = LSTM_LAYERS,
        dropout: float = DROPOUT,
        num_classes: int = 2,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # After BiLSTM: output per direction = hidden_size → total = 2 * hidden_size
        lstm_out_dim = hidden_size * 2

        # Auxiliary drug flag concatenated with LSTM output
        combined_dim = lstm_out_dim + 1   # +1 for drug_exposure_flag

        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x_seq: torch.Tensor, x_aux: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x_seq : (batch, T, input_size)
        x_aux : (batch, 1)  — drug_exposure_flag

        Returns
        -------
        logits : (batch, num_classes)
        """
        lstm_out, (h_n, _) = self.lstm(x_seq)    # lstm_out: (batch, T, 2*hidden)

        # Use the final time-step output (aggregates full sequence context)
        final_out = lstm_out[:, -1, :]             # (batch, 2*hidden)
        final_out = self.dropout(final_out)

        # Concatenate drug flag
        combined = torch.cat([final_out, x_aux], dim=1)   # (batch, 2*hidden+1)

        logits = self.classifier(combined)
        return logits


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 | Training Loop
# ─────────────────────────────────────────────────────────────────────────────

def train_lstm(
    model: BiLSTMClassifier,
    train_loader: DataLoader,
    class_weights: torch.Tensor,
    epochs: int = EPOCHS,
    lr: float = LR,
) -> list[float]:
    """Train the BiLSTM with weighted cross-entropy loss and Adam optimizer."""

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    model.train()
    loss_history = []

    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for x_seq, x_aux, y_batch in train_loader:
            x_seq, x_aux, y_batch = x_seq.to(DEVICE), x_aux.to(DEVICE), y_batch.to(DEVICE)

            optimizer.zero_grad()
            logits = model(x_seq, x_aux)
            loss   = criterion(logits, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()
        avg_loss = epoch_loss / len(train_loader)
        loss_history.append(avg_loss)

        if epoch % 10 == 0 or epoch == 1:
            print(f"    Epoch {epoch:3d}/{epochs}  |  Loss: {avg_loss:.4f}")

    return loss_history


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 | Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_lstm(
    model: BiLSTMClassifier,
    test_loader: DataLoader,
) -> dict:
    """Evaluate the trained BiLSTM on the test set."""
    model.eval()
    all_probs, all_preds, all_labels = [], [], []

    with torch.no_grad():
        for x_seq, x_aux, y_batch in test_loader:
            x_seq, x_aux = x_seq.to(DEVICE), x_aux.to(DEVICE)
            logits = model(x_seq, x_aux)
            probs  = torch.softmax(logits, dim=1)[:, 1]
            preds  = torch.argmax(logits, dim=1)

            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y_batch.numpy())

    y_true  = np.array(all_labels)
    y_pred  = np.array(all_preds)
    y_probs = np.array(all_probs)

    auc_score = roc_auc_score(y_true, y_probs)
    acc       = accuracy_score(y_true, y_pred)
    sens      = recall_score(y_true, y_pred, zero_division=0)
    prec      = precision_score(y_true, y_pred, zero_division=0)
    f1        = f1_score(y_true, y_pred, zero_division=0)
    cm        = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    spec      = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "auc":         round(float(auc_score), 4),
        "accuracy":    round(float(acc),       4),
        "sensitivity": round(float(sens),      4),
        "specificity": round(float(spec),      4),
        "precision":   round(float(prec),      4),
        "f1":          round(float(f1),        4),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "test_n":      int(len(y_true)),
        "y_true":      y_true,
        "y_probs":     y_probs,
    }


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 | ROC Comparison Plot (LSTM vs. LR side-by-side)
# ─────────────────────────────────────────────────────────────────────────────

def plot_roc_comparison(results: dict) -> None:
    """
    Generate a two-panel ROC comparison figure:
        Left  : AKI           (LSTM vs. Logistic Regression)
        Right : Cardiac Event (LSTM vs. Logistic Regression)
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle(
        "ROC Curve Comparison: BiLSTM vs. Logistic Regression\n"
        "MIMIC-III Sequences | Test Set (20% Stratified)",
        fontsize=13, fontweight="bold",
    )

    panels = [
        ("AKI",           results["AKI"],           "AKI (KDIGO-Defined)"),
        ("Cardiac_Event", results["Cardiac_Event"],  "Cardiac Event (4th UD MI)"),
    ]

    colors = {
        "lstm": ("#4a90d9", "#1a3c6e"),
        "lr":   ("#e8616e", "#8b1a1a"),
    }

    for ax, (key, data, title) in zip(axes, panels):
        # LSTM ROC
        fpr_l, tpr_l, _ = roc_curve(data["lstm"]["y_true"], data["lstm"]["y_probs"])
        ax.plot(fpr_l, tpr_l, color=colors["lstm"][0], lw=2.5,
                label=f"BiLSTM  (AUC = {data['lstm']['auc']:.4f})")

        # LR ROC — load from existing model
        lr_pkl = os.path.join(CLASSIFIER_DIR, f"{'aki' if key=='AKI' else 'cardiac_event'}_model.pkl")
        if os.path.exists(lr_pkl):
            lr_model = joblib.load(lr_pkl)
            fpr_r, tpr_r, _ = roc_curve(data["lr"]["y_true"], data["lr"]["y_probs"])
            ax.plot(fpr_r, tpr_r, color=colors["lr"][0], lw=2.5, linestyle="--",
                    label=f"Log. Regression (AUC = {data['lr']['auc']:.4f})")

        ax.plot([0, 1], [0, 1], color="#bdc3c7", lw=1.5, linestyle=":")
        ax.fill_between(fpr_l, tpr_l, alpha=0.08, color=colors["lstm"][0])

        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=10)
        ax.set_ylabel("True Positive Rate (Sensitivity)",      fontsize=10)
        ax.legend(loc="lower right", frameon=False, fontsize=9.5)
        ax.grid(alpha=0.25)
        ax.set_xlim([-0.01, 1.01])
        ax.set_ylim([-0.01, 1.05])

    plt.tight_layout()
    out_path = os.path.join(LSTM_OUT_DIR, "roc_comparison.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  ROC comparison chart → {out_path}")


def plot_training_loss(loss_aki: list, loss_card: list) -> None:
    """Plot training loss curves for both LSTM models."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("BiLSTM Training Loss Curves", fontsize=12, fontweight="bold")

    for ax, losses, label, color in [
        (ax1, loss_aki,  "AKI Classifier",           "#4a90d9"),
        (ax2, loss_card, "Cardiac Event Classifier",  "#e8616e"),
    ]:
        ax.plot(range(1, len(losses)+1), losses, color=color, lw=2)
        ax.set_title(label, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.grid(alpha=0.25)
        ax.set_ylim(bottom=0)

    plt.tight_layout()
    out_path = os.path.join(LSTM_OUT_DIR, "training_loss.png")
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Training loss curves → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 | Print Comparison Table
# ─────────────────────────────────────────────────────────────────────────────

def print_comparison_table(results: dict) -> None:
    """Print a side-by-side metrics comparison table to stdout."""
    sep = "═" * 72

    print(f"\n{sep}")
    print("  MODEL COMPARISON: BiLSTM vs. Logistic Regression")
    print(f"  Dataset: MIMIC-III | Test set: 20% stratified split")
    print(sep)

    metrics = ["auc", "accuracy", "sensitivity", "specificity", "precision", "f1"]
    labels  = ["AUC-ROC", "Accuracy", "Sensitivity", "Specificity", "Precision", "F1-Score"]

    for task_key, task_label in [("AKI", "AKI Detection"), ("Cardiac_Event", "Cardiac Event")]:
        data = results[task_key]
        print(f"\n  ── {task_label} ──")
        print(f"  {'Metric':<16}  {'BiLSTM':>10}  {'Log.Regress.':>14}  {'Winner':>8}")
        print(f"  {'-'*16}  {'-'*10}  {'-'*14}  {'-'*8}")
        for m, lbl in zip(metrics, labels):
            lstm_val = data["lstm"][m]
            lr_val   = data["lr"][m]
            winner   = "BiLSTM ✓" if lstm_val > lr_val else ("LR ✓" if lr_val > lstm_val else "Tie")
            print(f"  {lbl:<16}  {lstm_val:>10.4f}  {lr_val:>14.4f}  {winner:>8}")

    print(f"\n{sep}\n")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def _header(txt: str) -> None:
    print(f"\n{'═'*68}")
    print(f"  {txt}")
    print(f"{'═'*68}")


def run_model_for_target(
    target_name: str,
    X_seq: np.ndarray,
    X_aux: np.ndarray,
    y: np.ndarray,
    lr_model_path: str,
) -> tuple[dict, dict, list]:
    """
    Full pipeline for one target (AKI or Cardiac).
    Returns (lstm_metrics, lr_metrics, loss_history).
    """
    _header(f"TARGET: {target_name}")
    print(f"  Positive class prevalence: {y.mean()*100:.1f}%  ({y.sum()} / {len(y)})")

    if len(np.unique(y)) < 2:
        print(f"  [SKIP] Only one class present — cannot train binary classifier.")
        return {}, {}, []

    # ── Normalize sequence features ───────────────────────────────────────────
    N, T, F = X_seq.shape
    X_flat   = X_seq.reshape(N, -1)              # (N, T*F)
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X_flat).reshape(N, T, F).astype(np.float32)

    # ── Stratified split ─────────────────────────────────────────────────────
    idx = np.arange(N)
    tr_idx, te_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=42)

    X_seq_tr, X_seq_te = X_scaled[tr_idx], X_scaled[te_idx]
    X_aux_tr, X_aux_te = X_aux[tr_idx],    X_aux[te_idx]
    y_tr,     y_te     = y[tr_idx],        y[te_idx]

    # ── Class-balanced loss weights ───────────────────────────────────────────
    n_neg = (y_tr == 0).sum()
    n_pos = (y_tr == 1).sum()
    pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
    class_weights = torch.tensor([1.0, float(pos_weight)], dtype=torch.float32)
    print(f"  Class weights: [neg=1.0, pos={pos_weight:.2f}]")

    # ── DataLoaders ──────────────────────────────────────────────────────────
    train_ds = ClinicalSequenceDataset(X_seq_tr, X_aux_tr, y_tr)
    test_ds  = ClinicalSequenceDataset(X_seq_te, X_aux_te, y_te)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  drop_last=False)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

    # ── Build & train BiLSTM ─────────────────────────────────────────────────
    model = BiLSTMClassifier(input_size=F).to(DEVICE)
    print(f"\n  Architecture: BiLSTM({F} → {LSTM_HIDDEN}×2, layers={LSTM_LAYERS})"
          f" + FC(128+1 → 64 → 2)")
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {total_params:,}")
    print(f"\n  Training ({EPOCHS} epochs, lr={LR}, batch={BATCH_SIZE}):")

    loss_history = train_lstm(model, train_loader, class_weights)

    # ── Save model ────────────────────────────────────────────────────────────
    model_name = f"{'aki' if 'AKI' in target_name else 'cardiac'}_lstm.pt"
    model_path = os.path.join(LSTM_OUT_DIR, model_name)
    torch.save(model.state_dict(), model_path)
    print(f"  Saved LSTM model → {model_path}")

    # ── Evaluate BiLSTM ───────────────────────────────────────────────────────
    print(f"\n  Evaluating BiLSTM on test set (n={len(y_te)})...")
    lstm_metrics = evaluate_lstm(model, test_loader)

    # ── Evaluate LR (using same test indices) for fair comparison ─────────────
    lr_metrics = {}
    if os.path.exists(lr_model_path):
        lr_model = joblib.load(lr_model_path)

        # Reconstruct LR features from original (non-normalized) sequences
        X_seq_orig = X_seq[te_idx]   # original unnormalized
        X_aux_orig = X_aux[te_idx]
        y_te_orig  = y[te_idx]

        # Build LR feature vectors from sequences (mimics disease_classifier.py)
        lr_feats = _build_lr_features(X_seq_orig, X_aux_orig)

        y_pred_lr  = lr_model.predict(lr_feats)
        y_probs_lr = lr_model.predict_proba(lr_feats)[:, 1]

        lr_auc  = roc_auc_score(y_te_orig, y_probs_lr)
        lr_acc  = accuracy_score(y_te_orig, y_pred_lr)
        lr_sens = recall_score(y_te_orig,    y_pred_lr, zero_division=0)
        lr_prec = precision_score(y_te_orig, y_pred_lr, zero_division=0)
        lr_f1   = f1_score(y_te_orig,        y_pred_lr, zero_division=0)
        lr_cm   = confusion_matrix(y_te_orig, y_pred_lr)
        lr_tn, lr_fp, lr_fn, lr_tp = lr_cm.ravel() if lr_cm.shape == (2,2) else (0,0,0,0)
        lr_spec = lr_tn / (lr_tn + lr_fp) if (lr_tn + lr_fp) > 0 else 0.0

        lr_metrics = {
            "auc":         round(float(lr_auc),  4),
            "accuracy":    round(float(lr_acc),  4),
            "sensitivity": round(float(lr_sens), 4),
            "specificity": round(float(lr_spec), 4),
            "precision":   round(float(lr_prec), 4),
            "f1":          round(float(lr_f1),   4),
            "tp": int(lr_tp), "tn": int(lr_tn), "fp": int(lr_fp), "fn": int(lr_fn),
            "test_n":  int(len(y_te_orig)),
            "y_true":  y_te_orig,
            "y_probs": y_probs_lr,
        }

    return lstm_metrics, lr_metrics, loss_history


def _build_lr_features(X_seq: np.ndarray, X_aux: np.ndarray) -> pd.DataFrame:
    """
    Reconstruct the 7 hand-crafted LR features from raw sequence arrays.
    Mirrors the feature engineering in disease_classifier.py.
    """
    rows = []
    for i in range(len(X_seq)):
        seq  = X_seq[i]   # (T, 2)
        flag = X_aux[i, 0]

        creat = seq[:, CREAT_IDX]
        trop  = seq[:, TROPON_IDX]

        valid_c = creat[creat > 0]
        valid_t = trop[trop > 0]

        m_cr   = np.mean(valid_c) if len(valid_c) > 0 else 0
        max_cr = np.max(valid_c)  if len(valid_c) > 0 else 0
        sl_cr  = (valid_c[-1] - valid_c[0]) if len(valid_c) >= 2 else 0

        m_tr   = np.mean(valid_t) if len(valid_t) > 0 else 0
        max_tr = np.max(valid_t)  if len(valid_t) > 0 else 0
        sl_tr  = (valid_t[-1] - valid_t[0]) if len(valid_t) >= 2 else 0

        rows.append({
            "mean_creatinine":    m_cr,
            "max_creatinine":     max_cr,
            "creatinine_slope":   sl_cr,
            "mean_troponin":      m_tr,
            "max_troponin":       max_tr,
            "troponin_slope":     sl_tr,
            "drug_exposure_flag": flag,
        })
    return pd.DataFrame(rows)


def main() -> None:
    _header("Phase 5B | BiLSTM Disease Classifier — MIMIC-III")
    print("  Comparison target: Logistic Regression (Phase 5A)")
    print(f"  Device: {DEVICE} | Epochs: {EPOCHS} | Hidden: {LSTM_HIDDEN}×2 (BiDir)")

    # Load sequences
    _header("STEP 1 | Load MIMIC-III Sequences")
    X_seq, X_aux, y_aki, y_card = load_sequences()

    # ── AKI ──────────────────────────────────────────────────────────────────
    _header("STEP 2 | AKI Classifier")
    aki_lstm, aki_lr, aki_loss = run_model_for_target(
        target_name   = "AKI_Label",
        X_seq         = X_seq,
        X_aux         = X_aux,
        y             = y_aki,
        lr_model_path = os.path.join(CLASSIFIER_DIR, "aki_model.pkl"),
    )

    # ── Cardiac ───────────────────────────────────────────────────────────────
    _header("STEP 3 | Cardiac Event Classifier")
    card_lstm, card_lr, card_loss = run_model_for_target(
        target_name   = "Cardiac_Event_Label",
        X_seq         = X_seq,
        X_aux         = X_aux,
        y             = y_card,
        lr_model_path = os.path.join(CLASSIFIER_DIR, "cardiac_event_model.pkl"),
    )

    # ── Compile Results ───────────────────────────────────────────────────────
    all_results = {
        "AKI":           {"lstm": aki_lstm,  "lr": aki_lr},
        "Cardiac_Event": {"lstm": card_lstm, "lr": card_lr},
    }

    # ── Print Comparison Table ────────────────────────────────────────────────
    _header("STEP 4 | Results Comparison Table")
    print_comparison_table(all_results)

    # ── Plots ─────────────────────────────────────────────────────────────────
    _header("STEP 5 | Generating Plots")
    plot_roc_comparison(all_results)
    plot_training_loss(aki_loss, card_loss)

    # ── Save metrics JSON ─────────────────────────────────────────────────────
    json_results = {
        k: {
            "lstm": {m: v for m, v in v_dict["lstm"].items()
                     if m not in ("y_true", "y_probs")},
            "lr":   {m: v for m, v in v_dict["lr"].items()
                     if m not in ("y_true", "y_probs")},
        }
        for k, v_dict in all_results.items()
        if v_dict["lstm"] and v_dict["lr"]
    }
    json_path = os.path.join(LSTM_OUT_DIR, "metrics_comparison.json")
    with open(json_path, "w") as f:
        json.dump(json_results, f, indent=2)
    print(f"  Metrics JSON → {json_path}")

    _header("Phase 5B Complete")
    print(f"  All outputs written to: {LSTM_OUT_DIR}")
    print()


if __name__ == "__main__":
    main()
