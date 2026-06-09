# 🩺 Multi-Organ Digital Human Twin (MODHT)
### *A Deterministic, Clinically-Grounded Physiological Stress Simulator*

---

## 🏛️ Project Vision
The **Multi-Organ Digital Human Twin** is not just a dashboard; it is a full-stack **Biomedical Research Ecosystem**. It integrates population-level baseline modeling, longitudinal ICU trajectories, drug-toxicity mapping (SIDER), and machine learning (Logistic Regression) to simulate how human physiology shifts under the stress of disease and pharmacology.

---

## 🧭 Project Architecture: "The Iceberg"

### 🌌 Above the Surface (Frontend Dashboard)
The "Mission Control" frontend allows researchers to interact with the underlying physiological engines in real-time.
*   **Mission Control (Ph 1-7):** Switch between baseline stats, risk predictions, and systemic stressors.
*   **Live Simulation Port:** Visualize the shift in biomarkers (e.g., Creatinine, ALT) as organ systems interact.
*   **Cross-Organ Terminal:** A real-time console that explains common physiological couplings (e.g., "Cardiac stress increasing secondary renal load").

### 🌊 Below the Surface (The Backend Engine)
The true depth of the project lies in the **10+ Python modules** that handle the data ETL and model training:

#### 📂 Phase 1-2: Clinical Logic Core (`src/`)
*   **`egfr_calculator.py`:** Computes kidney function via the **CKD-EPI 2009/2021** consensus formulas.
*   **`liver_scoring.py`:** Categorizes liver injury according to **CIOMS DILI** conventions.
*   **`cardiac_scoring.py`:** Implements troponin ratio logic from the **4th Universal Definition of MI (2018)**.
*   **`interaction_engine.py`:** A **NumPy-driven matrix engine** that solves the "Systemic Stress" vector for multi-organ cascades.

#### 📂 Phase 3: Population Baseline (NHANES)
*   **`preprocess_nhanes.py`:** Cleans and merges 2,466 real-world adult records from the **NHANES 2017-2018 dataset**.
*   **`baseline_model.py`:** Uses **P1-P99 Winsorization** to generate reference distribution plots, correlation matrices, and stratified statistics.

#### 📂 Phase 4-5: Sequence Modeling & AI Prediction (MIMIC-III)
*   **`mimic_time_series_builder.py`:** Processes raw longitudinal ICU data from **MIMIC-III** into 3-step clinical sequences.
*   **`disease_classifier.py`:** Trains **Logistic Regression Models** (saved in `classifier_outputs/`) to predict Acute Kidney Injury (AKI) and Cardiac Events with high sensitivity.

#### 📂 Phase 6-7: Pharmacology & Simulation (SIDER)
*   **`drug_rule_engine.py`:** Maps **1,500+ drugs** from the **SIDER database** (Side Effect Resource) to their organ-specific toxicity weights using **MedDRA** terminology.
*   **`simulation_engine.py`:** Runs batch "What-If" clinical simulations on the NHANES population.

---

## 🧬 Clinical Standards Compliance
The project is built on verified medical literature:
1.  **Kidney:** CKD-EPI (Levey et al., 2009) & NKF/ASN 2021 Race-Removal Recommendations.
2.  **Liver:** CIOMS/RUCAM Drug-Induced Liver Injury (DILI) Standards.
3.  **Heart:** 4th Universal Definition of Myocardial Infarction (ESC/ACC/AHA/WHF 2018).
4.  **AKI:** KDIGO Clinical Practice Guidelines for Acute Kidney Injury.

---

## 🛠️ Technical Ecosystem
| Component | Technology |
|---|---|
| **Programming** | Python 3.10+, JavaScript (ES6+) |
| **Numerical Logic** | NumPy, Pandas, Scipy |
| **Machine Learning** | Scikit-Learn, Joblib |
| **Backend API**| FastAPI, Uvicorn |
| **Frontend UI** | HTML5, CSS3 (Glassmorphism), Ionicons |
| **Data Sources** | NHANES (CDC), MIMIC-III (MIT), SIDER (EMBL) |

---

## 🚦 How to Navigate the Project
1.  **Launch the Dashboard:** Run `npx serve .` to start the frontend on port 3000.
2.  **Launch the Engine:** Run `python server.py` to start the FastAPI bridge on port 8000.
3.  **Run Simulations (Web):** Use the *Stress Engine (Ph 7)* tab to simulate your first drug exposure (e.g., Gentamicin).
4.  **Review Training Evidence (Local):** Inspect the `baseline_outputs/` and `classifier_outputs/` folders to see the raw statistical and plotting evidence created by the backend scripts.

---
**Created for Advanced Digital Health Twin Research | 2026**
