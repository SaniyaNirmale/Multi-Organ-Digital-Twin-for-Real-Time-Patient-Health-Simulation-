"""
src/clinical_fusion.py
======================
High-Level Clinical Decision Support & Multi-Modal Fusion Engine.
Integrates Imaging, Lab Work, and Simulation into actionable hospital recommendations.
"""

from __future__ import annotations

class ClinicalFusionEngine:
    def __init__(self):
        self.risk_thresholds = {
            "critical": 0.7,
            "high": 0.4,
            "moderate": 0.2
        }

    def fuse_assessment(
        self, 
        lab_results: dict, 
        image_results: dict, 
        ml_risks: dict
    ) -> dict:
        """
        Combine multiple data modes into a unified Clinical Confidence Score.
        """
        fusion_score = 0.0
        findings = []
        
        # 1. Integrate ML Risks (Logistic Regression)
        aki_prob = ml_risks.get("aki_risk_prob", 0)
        card_prob = ml_risks.get("cardiac_risk_prob", 0)
        
        # 2. Integrate Image Findings (Deep Learning)
        # We boost the fusion score if images confirm lab suspicions
        image_aki_boost = 0.0
        if image_results.get("kidney", {}).get("status") == "Affected":
            image_aki_boost = 0.25
            findings.append("Radiological evidence of Kidney structural change detected.")

        image_card_boost = 0.0
        if image_results.get("heart", {}).get("status") == "Affected":
            image_card_boost = 0.30
            findings.append("Chest X-ray indicates Cardiac silhouette enlargement (Cardiomegaly).")

        # 3. Calculate Unified Organ Stress Indices
        kidney_unified = min(1.0, aki_prob + image_aki_boost)
        heart_unified  = min(1.0, card_prob + image_card_boost)
        
        # 4. Generate Clinical Recommendation (DSS)
        recommendation = "Maintain current monitoring protocol."
        priority = "Routine"
        
        if kidney_unified > self.risk_thresholds["critical"] or heart_unified > self.risk_thresholds["critical"]:
            recommendation = "CRITICAL: Immediate nephrology/cardiology consult recommended. Evaluate for dose cessation."
            priority = "Emergency"
        elif kidney_unified > self.risk_thresholds["high"] or heart_unified > self.risk_thresholds["high"]:
            recommendation = "HIGH RISK: Consider 50% dose reduction and daily biomarker tracking."
            priority = "Urgent"
        elif kidney_unified > self.risk_thresholds["moderate"]:
            recommendation = "MODERATE RISK: Monitor closely. Ensure adequate hydration and avoid concomitant nephrotoxins."
            priority = "Elevated"

        return {
            "unified_kidney_risk": round(kidney_unified, 4),
            "unified_heart_risk":  round(heart_unified, 4),
            "findings":            findings,
            "recommendation":      recommendation,
            "priority":            priority,
            "certainty":           "High (Multi-modal confirmed)" if (image_aki_boost > 0 or image_card_boost > 0) else "Moderate (Lab-only)"
        }

    def project_trajectory(self, baseline_egfr: float, stress_vector: float, steps: int = 24) -> list[dict]:
        """
        Simulate 6-month (24 weeks) kidney function trajectory.
        Simple linear-decay simulation for tutorial visibility.
        """
        trajectory = []
        current_egfr = baseline_egfr
        
        # stress_vector 0.1 -> ~0.5% drop per week
        # stress_vector 0.5 -> ~2% drop per week
        decay_rate = stress_vector * 0.05 
        
        for i in range(steps + 1):
            trajectory.append({
                "week": i,
                "egfr": round(current_egfr, 2)
            })
            current_egfr -= (current_egfr * decay_rate)
            current_egfr = max(10.0, current_egfr) # Floor at Stage 5
            
        return trajectory
