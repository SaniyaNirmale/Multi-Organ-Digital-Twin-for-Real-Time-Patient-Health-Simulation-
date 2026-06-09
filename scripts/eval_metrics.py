import pickle, joblib, numpy as np, pandas as pd, warnings, matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score, confusion_matrix, f1_score, precision_score, precision_recall_curve
from sklearn.model_selection import train_test_split
warnings.filterwarnings('ignore')
plt.switch_backend('Agg')

import os, sys
BASE = os.path.dirname(os.path.abspath(__file__))
MIMIC_DIR = os.path.join(BASE, 'mimic_outputs')
OUTPUT_DIR = os.path.join(BASE, 'classifier_outputs')
SEQ_PKL = os.path.join(MIMIC_DIR, 'sequence_dataset.pkl')
AKI_MODEL = os.path.join(OUTPUT_DIR, 'aki_model.pkl')
CARD_MODEL = os.path.join(OUTPUT_DIR, 'cardiac_event_model.pkl')
os.makedirs(OUTPUT_DIR, exist_ok=True)

CREAT_IDX = 0
TROPON_IDX = 1
AKI_KDIGO_DELTA    = 0.3
AKI_KDIGO_RATIO    = 1.5
TROPONIN_99URL     = 0.04
X_FEATURES = [
    'mean_creatinine','max_creatinine','creatinine_slope',
    'mean_troponin','max_troponin','troponin_slope','drug_exposure_flag'
]

with open(SEQ_PKL, 'rb') as fh:
    sequences = pickle.load(fh)

print(f'Total sequences loaded: {len(sequences)}')

rows = []
for s in sequences:
    seq_arr = s['sequence']
    flag    = s['drug_exposure_flag']

    creat_vals  = seq_arr[:, CREAT_IDX]
    valid_creat = creat_vals[~np.isnan(creat_vals)]
    m_cr   = np.nanmean(creat_vals) if len(valid_creat) > 0 else 0
    max_cr = np.nanmax(creat_vals)  if len(valid_creat) > 0 else 0
    slp_cr = (valid_creat[-1] - valid_creat[0]) if len(valid_creat) >= 2 else 0

    trop_vals  = seq_arr[:, TROPON_IDX]
    valid_trop = trop_vals[~np.isnan(trop_vals)]
    m_tr   = np.nanmean(trop_vals) if len(valid_trop) > 0 else 0
    max_tr = np.nanmax(trop_vals)  if len(valid_trop) > 0 else 0
    slp_tr = (valid_trop[-1] - valid_trop[0]) if len(valid_trop) >= 2 else 0

    aki_label = 0
    if len(valid_creat) >= 2:
        scr_base = valid_creat[0]
        scr_max  = np.max(valid_creat)
        delta    = scr_max - scr_base
        ratio    = (scr_max / scr_base) if scr_base > 0 else 1.0
        if (delta >= AKI_KDIGO_DELTA) or (ratio >= AKI_KDIGO_RATIO):
            aki_label = 1

    cardiac_label = 0
    if len(valid_trop) >= 1:
        if (np.max(valid_trop) > TROPONIN_99URL) and (slp_tr > 0):
            cardiac_label = 1

    rows.append({
        'subject_id':         s['subject_id'],
        'mean_creatinine':    m_cr,
        'max_creatinine':     max_cr,
        'creatinine_slope':   slp_cr,
        'mean_troponin':      m_tr,
        'max_troponin':       max_tr,
        'troponin_slope':     slp_tr,
        'drug_exposure_flag': flag,
        'AKI_Label':          aki_label,
        'Cardiac_Event_Label': cardiac_label
    })

df = pd.DataFrame(rows)
print(f'Feature matrix shape: {df.shape}')
print(f'AKI class distribution: {df["AKI_Label"].value_counts().to_dict()}')
print(f'Cardiac class distribution: {df["Cardiac_Event_Label"].value_counts().to_dict()}')

aki_model  = joblib.load(AKI_MODEL)
card_model = joblib.load(CARD_MODEL)

sep = '='*50
summary_results = []
all_model_data = []

for target, model in [('AKI_Label', aki_model), ('Cardiac_Event_Label', card_model)]:
    X = df[X_FEATURES]
    y = df[target]
    if y.nunique() < 2:
        print(f'{target}: Only one class present, skipping.')
        continue
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    y_pred  = model.predict(X_test)
    y_probs = model.predict_proba(X_test)[:, 1]
    auc_val  = roc_auc_score(y_test, y_probs)
    acc  = accuracy_score(y_test, y_pred)
    sens = recall_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0

    label = target.replace('_Label', '')
    print(sep)
    print(f'  MODEL: {label}')
    print(sep)
    print(f'  AUC-ROC     : {auc_val:.4f}')
    print(f'  Accuracy    : {acc:.4f}')
    print(f'  Sensitivity : {sens:.4f}  (Recall)')
    print(f'  Specificity : {spec:.4f}')
    print(f'  Precision   : {prec:.4f}')
    print(f'  F1-Score    : {f1:.4f}')
    print(f'  TP={tp}  TN={tn}  FP={fp}  FN={fn}')
    
    summary_results.append({
        'Model': label, 'AUC': auc_val, 'Accuracy': acc, 'Recall': sens, 
        'Specificity': spec, 'Precision': prec, 'F1': f1,
        'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn
    })
    
    all_model_data.append({
        'label': label, 'y_test': y_test, 'y_probs': y_probs, 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp, 'model': model
    })

# 1. Combined ROC Curves
from sklearn.metrics import roc_curve
plt.figure(figsize=(7, 6))
for data in all_model_data:
    fpr, tpr, _ = roc_curve(data['y_test'], data['y_probs'])
    plt.plot(fpr, tpr, lw=2, label=f"{data['label']} (AUC = {roc_auc_score(data['y_test'], data['y_probs']):.3f})")
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Combined Systemic ROC Curves')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.savefig(os.path.join(OUTPUT_DIR, 'combined_roc_curves.png'), dpi=200)
plt.close()

# 2. Combined Confusion Matrix (Subplots)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for i, data in enumerate(all_model_data):
    sns.heatmap([[data['tn'], data['fp']], [data['fn'], data['tp']]], 
                annot=True, fmt='d', cmap='Blues', ax=axes[i], cbar=False)
    axes[i].set_title(f"Confusion Matrix: {data['label']}")
    axes[i].set_xlabel('Predicted')
    axes[i].set_ylabel('Actual')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'combined_confusion_matrices.png'), dpi=200)
plt.close()

# 3. Feature Importance (Coefficients)
plt.figure(figsize=(10, 6))
importance_df = pd.DataFrame()
for data in all_model_data:
    coefs = data['model'].coef_[0]
    temp_df = pd.DataFrame({'Feature': X_FEATURES, 'Coefficient': coefs, 'Model': data['label']})
    importance_df = pd.concat([importance_df, temp_df])

sns.barplot(data=importance_df, x='Coefficient', y='Feature', hue='Model', palette='viridis')
plt.title('Clinical Feature Importance (Logistic Regression Coefficients)')
plt.grid(axis='x', alpha=0.3)
plt.savefig(os.path.join(OUTPUT_DIR, 'feature_importance.png'), dpi=200)
plt.close()

# 4. Biomarker Distribution (Systemic View)
plt.figure(figsize=(10, 6))
sns.boxplot(data=df.melt(id_vars=['subject_id'], value_vars=['mean_creatinine', 'mean_troponin']), 
            x='variable', y='value', palette='Set3')
plt.yscale('log')
plt.title('Systemic Biomarker Distribution (Population Baseline)')
plt.ylabel('Value (Log Scale)')
plt.savefig(os.path.join(OUTPUT_DIR, 'systemic_biomarker_distribution.png'), dpi=200)
plt.close()

# Save Summary Table
pd.DataFrame(summary_results).to_csv(os.path.join(OUTPUT_DIR, 'model_performance_summary.csv'), index=False)
print(sep)
print(f'  All combined visual assets saved to:\n  {OUTPUT_DIR}')
print(sep)
print('  Evaluation complete.')
print(sep)
