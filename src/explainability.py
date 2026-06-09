"""
src/explainability.py
=====================
XAI Utilities for BioTwin.
1. Grad-CAM for Organ Image Visualization.
2. What-If Scenario Simulator for Clinical Metrics.
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
import io
import os

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register forward hook to capture activations AND gradients
        self.target_layer.register_forward_hook(self.hook_fn)

    def hook_fn(self, module, input, output):
        # Save activations
        self.activations = output
        # Register a hook on the output tensor to save its gradient
        def save_grad(grad):
            self.gradients = grad
        self.activations.register_hook(save_grad)

    def save_activation(self, module, input, output):
        pass # Legacy, kept for compatibility if needed

    def save_gradient(self, module, grad_input, grad_output):
        pass # Legacy, kept for compatibility if needed

    def generate(self, input_tensor, class_idx=None):
        # Forward pass
        self.model.zero_grad()
        output = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = torch.argmax(output)
            
        # Backward pass
        output[0, class_idx].backward()
        
        # Pool the gradients across the channels
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        
        # Weighted sum of activations
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        
        # ReLU and normalization
        cam = F.relu(cam)
        cam -= cam.min()
        cam /= (cam.max() + 1e-10)
        
        # Resize to input image size
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode='bilinear', align_corners=False)
        return cam.detach().cpu().numpy()[0, 0]

def overlay_heatmap(img_bytes, heatmap, alpha=0.5, colormap=cv2.COLORMAP_JET):
    # Convert bytes to numpy array
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    original_size = (img.shape[1], img.shape[0])
    
    # Resize heatmap to match original image size
    heatmap = cv2.resize(heatmap, original_size)
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, colormap)
    
    # Superimpose the heatmap on original image
    superimposed_img = heatmap * alpha + img
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
    
    # Encode back to bytes
    _, buffer = cv2.imencode('.jpg', superimposed_img)
    return buffer.tobytes()

def run_what_if_analysis(models, base_data, mutations):
    """
    models: dict containing 'aki' and 'cardiac' joblib models
    base_data: dict with patient metrics
    mutations: list of dicts like {'field': 'creatinine', 'delta': 0.5}
    """
    results = []
    
    # Helper to build feature vector (matching server.py logic)
    def get_feats(d):
        return np.array([[
            float(d.get('creatinine', 0)),
            float(d.get('creatinine', 0)) + float(d.get('slope_cr', 0)), # Max Cr
            float(d.get('slope_cr', 0)),
            float(d.get('troponin', 0)),
            float(d.get('troponin', 0)) + float(d.get('slope_tr', 0)), # Max Tr
            float(d.get('slope_tr', 0)),
            int(d.get('drug_flag', 0))
        ]])

    # Base prediction
    base_feats = get_feats(base_data)
    p_aki_base = models['aki'].predict_proba(base_feats)[0, 1]
    p_card_base = models['cardiac'].predict_proba(base_feats)[0, 1]
    
    current_data = base_data.copy()
    
    for mut in mutations:
        field = mut['field']
        delta = mut['delta']
        
        # Apply change
        new_val = float(current_data.get(field, 0)) + delta
        scenario_data = current_data.copy()
        scenario_data[field] = new_val
        
        # FIX: Also update the SLOPE for the mutation to simulate an ACUTE event
        # This ensures the AI models (which rely heavily on trends) register the shift correctly.
        if field == 'creatinine':
            scenario_data['slope_cr'] = delta
        elif field == 'troponin':
            scenario_data['slope_tr'] = delta
        
        # Predict
        scen_feats = get_feats(scenario_data)
        p_aki_scen = models['aki'].predict_proba(scen_feats)[0, 1]
        p_card_scen = models['cardiac'].predict_proba(scen_feats)[0, 1]
        
        # Calculate shifts
        aki_shift = round((p_aki_scen - p_aki_base) * 100, 2)
        card_shift = round((p_card_scen - p_card_base) * 100, 2)
        
        # Return structured object that the dashboard expectations
        return {
            "aki": {"probability": aki_shift, "shift_pct": aki_shift},
            "cardiac": {"probability": card_shift, "shift_pct": card_shift},
            "base_aki_prob": round(p_aki_base, 4),
            "base_cardiac_prob": round(p_card_base, 4),
            "new_aki_prob": round(p_aki_scen, 4),
            "new_cardiac_prob": round(p_card_scen, 4),
            "scenarios": [{
                "scenario": f"Mutation Applied",
                "field": field,
                "aki_risk_change": aki_shift,
                "cardiac_risk_change": card_shift
            }]
        }
    
    return {"error": "No mutations provided"}
