#!/usr/bin/env python3
"""
=============================================================
 Model : Exam Readiness Predictor
 File  : readiness_exam.onnx
 Input : features  shape [1, 5]  float32
 Output: readiness_score  shape [1, 1]         float32
 Score < 0.5  → NOT READY ⚠️
 Score ≥ 0.5  → EXAM READY ✅

 Run   : python run_readiness_exam.py
 Needs : pip install onnxruntime numpy
=============================================================
"""

import numpy as np
import onnxruntime as rt
import os, sys

MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "readiness_exam.onnx")

FEATURES = [
    ('study_hours_norm', 'Total study hours / 100', '0.0–1.0'),
    ('practice_score', 'Practice exam avg / 100', '0.0–1.0'),
    ('syllabus_coverage', 'Fraction of syllabus covered', '0.0–1.0'),
    ('recency_norm', '1 − days_since_study / 14', '0.0–1.0'),
    ('prior_attempts_inv', '1 − failed_attempts / 3', '0.0–1.0'),
]

LABEL_LOW  = "NOT READY ⚠️"
LABEL_HIGH = "EXAM READY ✅"

# ── load model ──────────────────────────────────────────────────────────────
print(f"\nLoading {MODEL_FILE} ...")
try:
    session = rt.InferenceSession(MODEL_FILE)
except Exception as e:
    print(f"  ERROR: {e}")
    sys.exit(1)
print("  Model loaded OK\n")

def predict(values: list) -> dict:
    """
    Run inference.
    Args:
        values: list of 5 floats (in order of FEATURES above)
    Returns:
        dict with keys: score, label, confidence, bar
    """
    x      = np.array([values], dtype=np.float32)
    raw    = float(session.run(None, {"features": x})[0][0][0])
    label  = LABEL_HIGH if raw >= 0.5 else LABEL_LOW
    conf   = raw if raw >= 0.5 else 1.0 - raw
    filled = int(conf * 20)
    bar    = "█" * filled + "░" * (20 - filled)
    return {"score": raw, "label": label, "confidence": conf, "bar": bar}

def show(result: dict, values: list, scenario: str = ""):
    if scenario:
        print(f"  Scenario   : {scenario}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.6f}")
    print()

# ── built-in demo ────────────────────────────────────────────────────────────
SAMPLES = [
    {"label": "Underprepared", "values": [0.2, 0.5, 0.4, 0.3, 0.6], "expected": "NOT READY"},
    {"label": "Well-prepared", "values": [0.9, 0.85, 1.0, 0.9, 1.0], "expected": "EXAM READY"},
    {"label": "Borderline", "values": [0.6, 0.7, 0.8, 0.7, 0.8], "expected": "EXAM READY"},
]

print("=" * 60)
print(f"  Exam Readiness Predictor — Demo")
print("=" * 60 + "\n")
for s in SAMPLES:
    show(predict(s["values"]), s["values"], s["label"])

# ── interactive prompt ───────────────────────────────────────────────────────
feature_names = [f[0] for f in FEATURES]
print("✏️  Enter {} comma-separated values (or \'quit\'): ".format(5))
print("   Features: " + ", ".join(feature_names) + "\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit", "exit", "q"):
        print("Goodbye!")
        break
    if not raw:
        continue
    try:
        vals = [float(x.strip()) for x in raw.split(",")]
        if len(vals) != 5:
            print(f"   ⚠  Need exactly 5 values.  Got {len(vals)}.\n")
            continue
        show(predict(vals), vals)
    except ValueError:
        print("   ⚠  Numbers only, please.\n")
