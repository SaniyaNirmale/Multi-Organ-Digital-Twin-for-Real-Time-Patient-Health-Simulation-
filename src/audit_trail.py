import sqlite3
import json
from datetime import datetime
import os
from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.units import inch

DB_PATH = "audits.db"

def init_audit_db():
    """Initializes the SQLite database and prediction_logs table."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS prediction_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            patient_id TEXT,
            prediction_type TEXT,
            prediction_value REAL,
            confidence_low REAL,
            confidence_high REAL,
            contributing_factors TEXT,
            model_version TEXT,
            completeness_score REAL,
            clinical_explanation TEXT
        )
    """)
    conn.commit()
    conn.close()

def log_prediction(
    patient_id: str,
    prediction_type: str,
    prediction_value: float,
    factors: list[dict],
    explanation: str,
    completeness: float = 1.0,
    version: str = "v1.0.0"
):
    """Saves a structured prediction log entry."""
    # Placeholder confidence interval ±10%
    conf_low = prediction_value * 0.9
    conf_high = prediction_value * 1.1

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO prediction_logs (
            timestamp, patient_id, prediction_type, prediction_value, 
            confidence_low, confidence_high, contributing_factors, 
            model_version, completeness_score, clinical_explanation
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().isoformat(),
        str(patient_id),
        prediction_type,
        prediction_value,
        conf_low,
        conf_high,
        json.dumps(factors[:3]), # Top 3 factors
        version,
        completeness,
        explanation
    ))
    conn.commit()
    conn.close()

def get_audit_trail(patient_id: str):
    """Retrieves all logs for a specific patient, sorted by newest first."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("""
        SELECT * FROM prediction_logs 
        WHERE patient_id = ? 
        ORDER BY timestamp DESC
    """, (str(patient_id),))
    rows = cursor.fetchall()
    conn.close()
    
    results = []
    for row in rows:
        d = dict(row)
        d["contributing_factors"] = json.loads(d["contributing_factors"])
        results.append(d)
    return results

def generate_audit_pdf(patient_id: str, output_path: str):
    """Generates a professional PDF clinical audit report."""
    logs = get_audit_trail(patient_id)
    
    c = canvas.Canvas(output_path, pagesize=LETTER)
    width, height = LETTER
    
    # Header
    c.setFillColor(colors.HexColor("#6366f1"))
    c.rect(0, height - 100, width, 100, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 24)
    c.drawString(40, height - 60, "BioTwin Clinical Audit Report")
    c.setFont("Helvetica", 12)
    c.drawString(40, height - 80, f"Patient ID: {patient_id} | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    
    y = height - 140
    
    for log in logs:
        if y < 150: # Page break
            c.showPage()
            y = height - 60
            
        # Log Card
        c.setStrokeColor(colors.lightgrey)
        c.roundRect(30, y - 130, width - 60, 120, 8, stroke=1, fill=0)
        
        c.setFillColor(colors.black)
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, y - 30, f"{log['prediction_type']}")
        
        c.setFont("Helvetica", 10)
        c.setFillColor(colors.grey)
        c.drawString(50, y - 45, f"Timestamp: {log['timestamp']}")
        
        c.setFillColor(colors.black)
        c.setFont("Helvetica-Bold", 12)
        c.drawString(50, y - 65, f"Value: {log['prediction_value']*100:.1f}%")
        c.drawString(180, y - 65, f"CI: {log['confidence_low']*100:.0f}% — {log['confidence_high']*100:.0f}%")
        
        c.setFont("Helvetica-Oblique", 10)
        c.drawString(50, y - 85, f"Explanation: {log['clinical_explanation']}")
        
        # Contributing Factors
        c.setFont("Helvetica-Bold", 9)
        c.drawString(50, y - 105, "Top Contributing Factors:")
        factors = log['contributing_factors']
        fx = 50
        for f in factors:
            c.setFont("Helvetica", 8)
            c.drawString(fx, y - 118, f"{f['name']}: {f['impact']*100:.0f}%")
            fx += 120

        y -= 150

    c.save()
    return output_path

# Auto-initialize on import
init_audit_db()
