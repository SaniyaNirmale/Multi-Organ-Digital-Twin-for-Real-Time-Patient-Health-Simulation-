"""
report_extractor.py
===================
Medical Report Clinical Parameter Extraction Engine
Digital Human Twin | MODHT System

Extracts key biomarker values from:
    - PDF lab reports (text-layer via pdfplumber)
    - Scanned images / photo of reports (OCR via pytesseract + Pillow)
    - Raw pasted text strings

Extracts the following clinical parameters:
    --- DEMOGRAPHICS ---
    patterns = {
        'patient_name': [r"Patient Name:\s*(.*)", r"NAME:\s*(.*)", r"Name:\s*(.*)"],
        'patient_id': [r"Patient ID:\s*(\w+)", r"ID:\s*(\w+)", r"MRN:\s*(\w+)"],
        'age': [r"Age:\s*(\d+)", r"AGE:\s*(\d+)"],
        'sex': [r"Sex:\s*(\w+)", r"Gender:\s*(\w+)", r"SEX:\s*(\w+)"],
        'weight': [r"Weight:\s*([\d\.]+)\s*kg", r"Weight:\s*([\d\.]+)\s*lbs"],
        'height': [r"Height:\s*([\d\.]+)\s*cm", r"Height:\s*([\d\.]+)\s*in"],
        
        # --- KIDNEY (RENAL) ---
        'creatinine': [r"Creatinine:\s*([\d\.]+)", r"Serum Creatinine:\s*([\d\.]+)"],
        'bun': [r"BUN:\s*([\d\.]+)", r"Blood Urea Nitrogen:\s*([\d\.]+)"],
        
        # --- LIVER (HEPATIC) ---
        'alt': [r"ALT:\s*([\d\.]+)", r"SGPT:\s*([\d\.]+)", r"Alanine Aminotransferase:\s*([\d\.]+)"],
        'ast': [r"AST:\s*([\d\.]+)", r"SGOT:\s*([\d\.]+)", r"Aspartate Aminotransferase:\s*([\d\.]+)"],
        'bilirubin': [r"Bilirubin:\s*([\d\.]+)", r"Total Bilirubin:\s*([\d\.]+)"],
        
        # --- CARDIAC ---
        'troponin': [r"Troponin:\s*([\d\.]+)", r"Troponin-I:\s*([\d\.]+)", r"Troponin-T:\s*([\d\.]+)"],
        'pro_bnp': [r"NT-proBNP:\s*([\d\.]+)", r"proBNP:\s*([\d\.]+)"],
        
        # --- METABOLIC & INFLAMMATORY ---
        'glucose': [r"Glucose:\s*([\d\.]+)", r"Serum Glucose:\s*([\d\.]+)"],
        'hba1c': [r"HbA1c:\s*([\d\.]+)", r"Hemoglobin A1c:\s*([\d\.]+)"],
        'cholesterol': [r"Cholesterol:\s*([\d\.]+)", r"Total Cholesterol:\s*([\d\.]+)"],
        'crp': [r"CRP:\s*([\d\.]+)", r"C-Reactive Protein:\s*([\d\.]+)"]
    }   — HbA1c (optional)
    glucose      (mg/dL)   — Fasting Glucose (optional)
    crp          (mg/L)    — hs-CRP (optional)

Returns a structured dict with extracted values, confidence flags,
and extraction source info for audit purposes.

Usage (standalone):
    python report_extractor.py sample_report.pdf
    python report_extractor.py sample_report.jpg
"""

from __future__ import annotations

import io
import os
import re
import sys
import warnings
from typing import Optional

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# BIOMARKER REGEX PATTERNS
# Each pattern: (named group 'val') captures the numeric value (or string).
# Multiple aliases per biomarker for different lab report formats.
# ─────────────────────────────────────────────────────────────────────────────

PATTERNS: dict[str, list[str]] = {
    "patient_name": [
        r"(?:patient\s+name|name)[:\s]+(?P<val>[a-zA-Z \t\.]+?)(?=\r|\n|$)",
        r"NAME[:\s]+(?P<val>[a-zA-Z \t\.]+?)(?=\r|\n|$)"
    ],
    "patient_id": [
        r"(?:patient\s+id|id|mrn|hospital\s+no)[:\s]+(?P<val>[a-zA-Z0-9\-\/]+)\b",
    ],

    # --- VITALS (NUMERIC) ---
    "weight": [
        r"weight[:\s]+(?P<val>\d+\.?\d*)\s*(?:kg|lb|pounds)?",
    ],
    "height": [
        r"height[:\s]+(?P<val>\d+\.?\d*)\s*(?:cm|in|ft)?",
    ],

    # --- RENAL (NUMERIC) ---
    "creatinine": [
        r"(?:serum\s+)?creatinine[:\s]+(?P<val>\d+\.?\d*)\s*(?:mg/dl)?",
        r"(?:SCr|Scr|S\.Cr)[:\s]+(?P<val>\d+\.?\d*)\s*(?:mg/dl)?",
    ],
    "bun": [
        r"(?:BUN|blood\s+urea\s+nitrogen)[:\s]+(?P<val>\d+\.?\d*)\s*(?:mg/dl)?",
    ],

    # --- LIVER (NUMERIC) ---
    "alt": [
        r"(?:ALT|SGPT)[:\s/()a-z]*(?P<val>\d+\.?\d*)\s*(?:U/L|IU/L|u/l)?",
    ],
    "ast": [
        r"(?:AST|SGOT)[:\s/()a-z]*(?P<val>\d+\.?\d*)\s*(?:U/L|IU/L|u/l)?",
    ],
    "bilirubin": [
        r"(?:bilirubin|total\s+bilirubin)[:\s]+(?P<val>\d+\.?\d*)\s*(?:mg/dl)?",
    ],

    # --- CARDIAC (NUMERIC) ---
    "troponin": [
        r"troponin\s*[IT]?[:\s]+(?P<val>\d+\.?\d*)\s*(?:ng/mL|ng/ml|ug/L)?",
        r"(?:cTnI|cTnT)[:\s]+(?P<val>\d+\.?\d*)\s*(?:ng/mL)?",
    ],

    # --- METABOLIC & INFLAMMATORY (NUMERIC) ---
    "glucose": [
        r"(?:fasting\s+)?(?:plasma\s+)?glucose[:\s]+(?P<val>\d+\.?\d*)\s*(?:mg/dL|mg/dl)?",
    ],
    "hba1c": [
        r"(?:HbA1c|Hemoglobin\s*A1c|glycated\s*hemoglobin)[:\s]+(?P<val>\d+\.?\d*)\s*%?",
    ],
    "cholesterol": [
        r"(?:cholesterol|total\s+cholesterol)[:\s]+(?P<val>\d+\.?\d*)\s*(?:mg/dl)?",
    ],
    "crp": [
        r"(?:hs-CRP|hsCRP|C-reactive\s+protein|CRP)[:\s]+(?P<val>\d+\.?\d*)\s*(?:mg/L|mg/l)?",
    ],

    # --- BASICS ---
    "age": [
        r"(?:age|patient\s+age)[:\s]+(?P<val>\d{1,3})\s*(?:years|yr|y\.?o\.?)?",
    ],
    "sex": [
        r"(?:sex|gender)[:\s]+(?P<val>male|female|M|F)\b",
    ],
}

# Physiological range guards
RANGE_GUARDS: dict[str, tuple[float, float]] = {
    "creatinine": (0.1, 20.0),
    "alt":        (1.0, 5000.0),
    "ast":        (1.0, 5000.0),
    "troponin":   (0.0, 100.0),
    "hba1c":      (3.0, 20.0),
    "glucose":    (20.0, 1000.0),
    "crp":        (0.0, 500.0),
    "age":        (1.0, 130.0),
    "weight":     (5.0, 500.0),
    "height":     (30.0, 250.0),
    "cholesterol":(50.0, 1000.0),
    "bilirubin":  (0.1, 50.0),
    "bun":        (1.0, 200.0)
}


# ─────────────────────────────────────────────────────────────────────────────
# TEXT EXTRACTION BACKENDS
# ─────────────────────────────────────────────────────────────────────────────

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from a PDF file using pdfplumber (text-layer PDFs)."""
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
        raw = "\n".join(pages)
        if raw.strip():
            return raw
        # If no text layer, fall through to OCR
        return _ocr_pdf_pages(file_bytes)
    except ImportError:
        return _ocr_pdf_pages(file_bytes)
    except Exception:
        return _ocr_pdf_pages(file_bytes)


def _ocr_pdf_pages(file_bytes: bytes) -> str:
    """OCR fallback for scanned PDFs — convert pages to images then OCR."""
    try:
        import pdfplumber
        from PIL import Image
        import pytesseract

        text_parts = []
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                img = page.to_image(resolution=200).original
                text_parts.append(pytesseract.image_to_string(img))
        return "\n".join(text_parts)
    except Exception as e:
        return f"[PDF OCR FAILED: {e}]"


def extract_text_from_image(file_bytes: bytes) -> str:
    """OCR text from a lab report image using pytesseract."""
    try:
        from PIL import Image
        import pytesseract

        img = Image.open(io.BytesIO(file_bytes))

        # Convert to RGB if needed
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")

        # Upscale small images for better OCR accuracy
        w, h = img.size
        if max(w, h) < 1000:
            scale = 1000 / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

        # Use PSM 6 (single block of text) for structured lab reports
        text = pytesseract.image_to_string(img, config="--psm 6")
        return text
    except Exception as e:
        return f"[IMAGE OCR FAILED: {e}]"


def extract_text_from_raw(text: str) -> str:
    """Pass through plain text directly."""
    return text


# ─────────────────────────────────────────────────────────────────────────────
# CORE EXTRACTION ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def _extract_numeric(text: str, field: str) -> Optional[float]:
    """
    Try all regex patterns for a numeric field.
    Returns the first plausible match, or None.
    """
    lo, hi = RANGE_GUARDS.get(field, (0, 1e9))
    for pattern in PATTERNS[field]:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            try:
                val = float(match.group("val"))
                if lo <= val <= hi:
                    return round(val, 4)
            except (ValueError, IndexError):
                continue
    return None


def _extract_sex(text: str) -> Optional[str]:
    """Extract biological sex from report text."""
    for pattern in PATTERNS["sex"]:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            raw = match.group("val").strip().lower()
            if raw in ("m", "male"):
                return "male"
            if raw in ("f", "female"):
                return "female"
    return None


def extract_parameters(text: str) -> dict:
    """
    Core extraction function. Runs all patterns on the normalized text.

    Parameters
    ----------
    text : str
        Raw text from a lab report (PDF, OCR, or manual paste).

    Returns
    -------
    dict
        {
          "extracted": { field: value| None },
          "found":     [ list of successfully extracted fields ],
          "missing":   [ list of fields not found ],
          "raw_text_preview": str (first 300 chars),
        }
    """
    # Normalize whitespace and common OCR artifacts
    text_norm = re.sub(r"[ \t]+", " ", text)
    text_norm = re.sub(r"\r\n", "\n", text_norm)

    # OCR Fix: Fix common misreads in numeric contexts (e.g., "1 . 2" -> "1.2")
    # 1. Remove spaces between digits and decimals
    text_norm = re.sub(r"(\d)\s*\.\s*(\d)", r"\1.\2", text_norm)
    # 2. Fix 'O' or 'o' being read instead of '0' in what looks like a number
    # (Matches O/o preceded or followed by a digit or decimal)
    text_norm = re.sub(r"(?<=\d)[Oo]", "0", text_norm)
    text_norm = re.sub(r"[Oo](?=\d)", "0", text_norm)
    # 3. Fix 'l' or 'I' being read instead of '1' (more risky, but common)
    # Only if surrounded by digits
    text_norm = re.sub(r"(?<=\d)[lI](?=\d)", "1", text_norm)

    numeric_fields = ["creatinine", "alt", "ast", "troponin", "hba1c", "glucose", "crp", "age",
                      "weight", "height", "cholesterol", "bilirubin", "bun"]
    essential_fields = ["creatinine", "alt", "ast", "troponin", "age"]

    extracted: dict[str, object] = {}

    for field in numeric_fields:
        extracted[field] = _extract_numeric(text_norm, field)

    extracted["sex"] = _extract_sex(text_norm)
    
    # --- Demographics (String Extraction) ---
    for field in ["patient_name", "patient_id"]:
        for pattern in PATTERNS[field]:
            match = re.search(pattern, text_norm, re.IGNORECASE)
            if match:
                extracted[field] = match.group("val").strip().title()
                break
        if field not in extracted:
            extracted[field] = None

    found   = [f for f, v in extracted.items() if v is not None]
    missing = [f for f in (essential_fields + ["sex"]) if extracted.get(f) is None]

    return {
        "extracted":         extracted,
        "found":             found,
        "missing":           missing,
        "essential_complete": len([f for f in essential_fields if extracted.get(f)]) >= 3,
        "raw_text_preview":  text_norm[:400].strip(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API — ACCEPTS FILE BYTES + MIME TYPE
# ─────────────────────────────────────────────────────────────────────────────

def extract_from_file(file_bytes: bytes, content_type: str) -> dict:
    """
    Entry point for the FastAPI endpoint.

    Parameters
    ----------
    file_bytes : bytes   — raw file content
    content_type : str   — MIME type (application/pdf, image/jpeg, image/png, text/plain)

    Returns
    -------
    dict  — same structure as extract_parameters() + extraction_method
    """
    ct = content_type.lower()

    if "pdf" in ct:
        text = extract_text_from_pdf(file_bytes)
        method = "PDF Text Layer / PDF OCR"
    elif any(x in ct for x in ("image", "jpeg", "jpg", "png", "tiff", "bmp", "webp")):
        text = extract_text_from_image(file_bytes)
        method = "Tesseract OCR"
    elif "text" in ct:
        text = file_bytes.decode("utf-8", errors="replace")
        method = "Plain Text"
    else:
        # Try PDF first, then image OCR
        text = extract_text_from_pdf(file_bytes)
        method = "Auto-detect"

    result = extract_parameters(text)
    result["extraction_method"] = method
    result["char_count"] = len(text)

    return result


# ─────────────────────────────────────────────────────────────────────────────
# CLI DEMO
# ─────────────────────────────────────────────────────────────────────────────

def _demo():
    # Simulate a typical lab report text
    demo_text = """
    PATIENT LAB REPORT
    ------------------
    Name   : John Doe
    Age    : 55 years
    Sex    : Male

    BIOCHEMISTRY PANEL
    Serum Creatinine     : 1.3 mg/dL
    ALT (SGPT)           : 85 U/L
    AST (SGOT)           : 70 U/L
    HbA1c                : 6.2 %
    Fasting Glucose      : 112 mg/dL
    hs-CRP               : 3.1 mg/L

    CARDIAC MARKERS
    Troponin I           : 0.08 ng/mL

    Reference ranges provided by lab. Not for clinical use without physician review.
    """

    result = extract_parameters(demo_text)

    print("\n" + "="*60)
    print("  REPORT EXTRACTOR — DEMO RUN")
    print("="*60)
    print(f"\n  Fields found   : {result['found']}")
    print(f"  Fields missing : {result['missing']}")
    print(f"  Essentials OK  : {result['essential_complete']}")
    print(f"\n  Extracted Values:")
    for field, val in result["extracted"].items():
        status = "OK" if val is not None else "NOT FOUND"
        print(f"    {field:<15}: {str(val):<12}  [{status}]")
    print("="*60 + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        fpath = sys.argv[1]
        with open(fpath, "rb") as f:
            data = f.read()
        ext = os.path.splitext(fpath)[1].lower()
        ct_map = {".pdf": "application/pdf", ".jpg": "image/jpeg",
                  ".jpeg": "image/jpeg", ".png": "image/png", ".txt": "text/plain"}
        ct = ct_map.get(ext, "application/octet-stream")
        result = extract_from_file(data, ct)
        import json
        print(json.dumps({k: v for k, v in result.items()
                          if k != "raw_text_preview"}, indent=2))
    else:
        _demo()
