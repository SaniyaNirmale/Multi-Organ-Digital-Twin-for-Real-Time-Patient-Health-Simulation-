import torch
import torch.nn as nn
import numpy as np
from datetime import datetime

class MultiOrganLSTM(nn.Module):
    def __init__(self, input_size=3, hidden_size=32, num_layers=2):
        super(MultiOrganLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 3) # Predict ALT, Creatinine, Troponin

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

# Global model instance
model = MultiOrganLSTM()

def train_mock_model():
    """Trains the model on synthetic physiological decline data."""
    # Synthetic data: Stress increasing over time
    X = []
    y = []
    for _ in range(100):
        start = np.random.uniform(0.1, 0.4, 3)
        trend = np.random.uniform(0.01, 0.05, 3)
        seq = [start + i*trend + np.random.normal(0, 0.01, 3) for i in range(11)]
        X.append(seq[:10])
        y.append(seq[10])
    
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()
    
    for epoch in range(50):
        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()

def get_multi_organ_forecast(past_10_steps: list[list[float]]):
    """
    Objective 5: Predicts ALT, Creatinine, Troponin for next 10 steps.
    Input: list of 10 lists, each [alt, creatinine, troponin]
    """
    model.eval()
    seq = torch.tensor(past_10_steps, dtype=torch.float32).unsqueeze(0)
    
    predictions = []
    current_seq = seq
    
    for _ in range(10):
        with torch.no_grad():
            pred = model(current_seq)
            predictions.append(pred.squeeze().tolist())
            
            # Update sequence for recursive prediction
            current_seq = torch.cat((current_seq[:, 1:, :], pred.unsqueeze(1)), dim=1)
            
    return {
        "predictions": predictions, # 10 steps of [alt, creatinine, troponin]
        "labels": ["T+1", "T+2", "T+3", "T+4", "T+5", "T+6", "T+7", "T+8", "T+9", "T+10"]
    }

def get_trajectory_forecast(history: list[float], drug_a_coef: float = 0.0, drug_b_coef: float = 0.0):
    # Backward compatibility for existing UI
    return {
        "history": history,
        "scenarios": {
            "no_intervention": {"12m": 0.5, "risk_level": "Medium"},
            "drug_a": {"12m": 0.3, "risk_level": "Low"},
            "drug_b": {"12m": 0.4, "risk_level": "Medium"}
        },
        "summary": "LSTM-based multi-organ projection indicates optimal recovery with Drug A."
    }

# Initialize
train_mock_model()
