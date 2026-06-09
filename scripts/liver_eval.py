import os, pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix, roc_curve, classification_report
from sklearn.model_selection import train_test_split

# Setup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'nhanes_2017_2018_multi_organ_clean.csv')
OUT_DIR = os.path.join(BASE_DIR, 'results_images')
os.makedirs(OUT_DIR, exist_ok=True)

print("--- Liver Risk Diagnostic Evaluation ---")

# Load Data
df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df)} NHANES records.")

# 1. Define Liver Risk Ground Truth (Clinical Standard: ALT > 40 U/L)
# Reference: American College of Gastroenterology (ACG) Clinical Guideline
df['Liver_Risk_Label'] = (df['LBXALT'] > 40).astype(int)

print(f"Liver Risk Distribution:\n{df['Liver_Risk_Label'].value_counts()}")

# 2. Features for Liver Risk Prediction
# We use Age, Gender, and AST (Aspartate Aminotransferase) as predictors
X = df[['RIDAGEYR', 'RIAGENDR', 'LBXAST', 'LBXSCR', 'LBXGH']]
y = df['Liver_Risk_Label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Train Classifier
model = LogisticRegression(class_weight='balanced')
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_probs = model.predict_proba(X_test)[:, 1]

# 4. Metrics
auc = roc_auc_score(y_test, y_probs)
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"\nResults:")
print(f"AUC: {auc:.4f}")
print(f"Accuracy: {acc:.4f}")
print(classification_report(y_test, y_pred))

# 5. Visuals
# A. ROC Curve
plt.figure(figsize=(6,5))
fpr, tpr, _ = roc_curve(y_test, y_probs)
plt.plot(fpr, tpr, color='#e67e22', lw=2, label=f'Liver Risk ROC (AUC = {auc:.3f})')
plt.plot([0, 1], [0, 1], color='#95a5a6', linestyle='--')
plt.title('Liver Risk Diagnostic Performance (NHANES)')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(os.path.join(OUT_DIR, 'liver_risk_roc.png'), dpi=200)
plt.close()

# B. Confusion Matrix
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges')
plt.title('Liver Risk Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig(os.path.join(OUT_DIR, 'liver_confusion_matrix.png'), dpi=200)
plt.close()

# C. Feature Importance
plt.figure(figsize=(8,6))
importance = model.coef_[0]
features = X.columns
sns.barplot(x=importance, y=features, palette='Oranges_r')
plt.title('Predictive Weight of Liver Risk Biomarkers')
plt.savefig(os.path.join(OUT_DIR, 'liver_feature_importance.png'), dpi=200)
plt.close()

print(f"\nAll liver results saved to {OUT_DIR}")
