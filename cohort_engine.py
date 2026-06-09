import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# ── Mock Cohort Data Generation ──────────────────────────────────────────────
def generate_cohort(size=500):
    """Generates a realistic synthetic clinical cohort."""
    np.random.seed(42)
    ages = np.random.randint(18, 90, size)
    # 0: Diabetes, 1: Hypertension, 2: Obesity, 3: CKD, 4: Normal
    diagnosis_codes = np.random.randint(0, 5, size)
    
    # Stress scores (0-1) for each organ
    kidney_stress = np.random.beta(2, 5, size)
    liver_stress  = np.random.beta(2, 6, size)
    heart_stress  = np.random.beta(3, 4, size)
    
    # Outcomes: 0: Stable, 1: Deteriorated, 2: Hospitalized
    outcomes = []
    for k, h in zip(kidney_stress, heart_stress):
        if k > 0.7 or h > 0.7: outcomes.append(2)
        elif k > 0.4 or h > 0.4: outcomes.append(1)
        else: outcomes.append(0)
        
    return pd.DataFrame({
        "age": ages,
        "diagnosis": diagnosis_codes,
        "kidney_stress": kidney_stress,
        "liver_stress": liver_stress,
        "heart_stress": heart_stress,
        "outcome": outcomes
    })

COHORT_DF = generate_cohort()

def get_cohort_benchmark(patient_profile, organ_name):
    """Finds similar patients and returns benchmarking statistics."""
    # Vectorize patient
    target_vec = np.array([[
        patient_profile.get("age", 50),
        patient_profile.get("diagnosis_code", 4), # Default Normal
        patient_profile.get("comorbidity_score", 0)
    ]])
    
    # Vectorize cohort (simplified to age + diagnosis)
    cohort_vecs = COHORT_DF[["age", "diagnosis"]].values
    # Add dummy comorbidity column for similarity
    cohort_vecs = np.column_stack([cohort_vecs, np.zeros(len(cohort_vecs))])
    
    # Calculate similarity
    similarities = cosine_similarity(target_vec, cohort_vecs)[0]
    top_indices = np.argsort(similarities)[-50:][::-1]
    matched_cohort = COHORT_DF.iloc[top_indices]
    
    # Target stress score
    target_score = patient_profile.get("current_stress_score", 0.3)
    organ_key = f"{organ_name.lower()}_stress"
    cohort_scores = matched_cohort[organ_key].values
    
    # Calculations
    percentile = (cohort_scores < target_score).mean() * 100
    mean_val = cohort_scores.mean()
    median_val = np.median(cohort_scores)
    q3_threshold = np.percentile(cohort_scores, 75)
    
    # Similar patient outcomes (top 10)
    top_10 = matched_cohort.head(10)
    outcome_map = {0: "Stable", 1: "Deteriorated", 2: "Hospitalized"}
    similar_outcomes = [
        {"id": f"Patient {chr(65+i)}", "outcome": outcome_map[row["outcome"]]}
        for i, (idx, row) in enumerate(top_10.iterrows())
    ]
    
    # Benchmark statement
    diag_map = {0: "diabetic", 1: "hypertensive", 2: "obese", 3: "CKD", 4: "healthy"}
    diag_str = diag_map.get(patient_profile.get("diagnosis_code", 4), "similar")
    statement = f"This patient's {organ_name} stress is higher than {int(percentile)}% of {diag_str} patients in the matched cohort."
    
    return {
        "percentile_rank": round(percentile, 1),
        "cohort_mean": round(mean_val, 3),
        "cohort_median": round(median_val, 3),
        "high_risk_threshold": round(q3_threshold, 3),
        "target_score": round(target_score, 3),
        "similar_patient_outcomes": similar_outcomes,
        "benchmark_statement": statement,
        "cohort_spread": cohort_scores.tolist()
    }
