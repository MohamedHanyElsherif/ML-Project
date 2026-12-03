"""
Part A - how to use the saved model from the GUI.

The .joblib file contains preprocessing and the regressor. Build a one-row DataFrame
with the original column names and calls .predict().

Run from the project root:
    python part_a_numerical/predict_example.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_DIR / "models"

# 1. Load the model and its metadata.
model = joblib.load(MODELS_DIR / "part_a_best_model.joblib")
meta = json.loads((MODELS_DIR / "part_a_model_meta.json").read_text(encoding="utf-8"))

print("model     :", meta["best_model"])
print("target    :", meta["target"]["name"], "-", meta["target"]["description"],
      f"({meta['target']['min']}-{meta['target']['max']})")
print("test R2   :", meta["test_metrics"][meta["best_model"]]["R2"])
print("n inputs  :", len(meta["input_order"]))

# 2. Build one student. Start from the defaults in the metadata (median for numbers, most common
#    value for text), then overwrite only the fields the GUI actually asks the user for.
student = {name: info["default"] for name, info in meta["features"].items()}
student.update({
    "G1": 13,            # first period grade  (0-20)
    "G2": 14,            # second period grade (0-20)
    "studytime": 3,      # 1 = <2h, 2 = 2-5h, 3 = 5-10h, 4 = >10h per week
    "failures": 0,       # number of past class failures
    "absences": 4,
    "higher": "yes",     # wants to take higher education
    "course": "math",
})

X_one = pd.DataFrame([student])[meta["input_order"]]

# 3. Predict, and clip to the valid grade range so the GUI never shows 20.4 or -0.3.
raw = float(model.predict(X_one)[0])
prediction = min(max(raw, meta["target"]["min"]), meta["target"]["max"])
print(f"\npredicted final grade G3: {prediction:.1f} / 20   (raw model output {raw:.3f})")

# 4. The GUI can also offer the two required models side by side.
for name, relative_path in meta["models"].items():
    other = joblib.load(PROJECT_DIR / relative_path)
    print(f"  {name:<40} -> {float(other.predict(X_one)[0]):.2f}")
