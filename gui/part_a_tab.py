"""Streamlit form and prediction helpers for the saved grade models."""

import json
from pathlib import Path

import joblib
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_DIR / "models"

# The fields the user actually fills in. Everything else in the model is filled from the
# defaults stored in the metadata, so the form stays short instead of asking for 33 values.
FORM_FIELDS = [
    ("G1", "First period grade (0-20)"),
    ("G2", "Second period grade (0-20)"),
    ("studytime", "Weekly study time: 1 = <2h, 2 = 2-5h, 3 = 5-10h, 4 = >10h"),
    ("failures", "Number of past class failures"),
    ("absences", "School absences"),
    ("Medu", "Mother's education: 0 = none ... 4 = higher"),
    ("goout", "Going out with friends: 1 = very low ... 5 = very high"),
    ("higher", "Wants to take higher education"),
    ("schoolsup", "Extra educational support from the school"),
    ("course", "Course subject"),
]


def load_part_a():
    """Return {model name: fitted pipeline} and the metadata dictionary."""
    meta = json.loads((MODELS_DIR / "part_a_model_meta.json").read_text(encoding="utf-8"))
    models = {name: joblib.load(PROJECT_DIR / path) for name, path in meta["models"].items()}
    models["Best model: " + meta["best_model"]] = joblib.load(PROJECT_DIR / meta["best_model_file"])
    return models, meta


def predict_grade(model, meta, user_inputs):
    """Predict G3 from a dict of the fields the user filled in.

    Missing fields fall back to the default stored in the metadata (median for numbers, most
    common value for categories), and the result is clipped to the valid 0-20 grade range.
    """
    row = {name: info["default"] for name, info in meta["features"].items()}
    row.update(user_inputs)
    X_one = pd.DataFrame([row])[meta["input_order"]]
    raw = float(model.predict(X_one)[0])
    return min(max(raw, meta["target"]["min"]), meta["target"]["max"]), raw


def render():
    """Draw the Part A tab. Called from the team's main Streamlit app."""
    import streamlit as st

    models, meta = load_part_a()

    st.subheader("Predict a student's final grade")
    st.caption(
        f"{meta['dataset']} - target {meta['target']['name']} "
        f"({meta['target']['min']}-{meta['target']['max']}). "
        f"Selected candidate ({meta['best_model']}) test R2 = "
        f"{meta['test_metrics'][meta['best_model']]['R2']:.3f}"
    )

    model_name = st.selectbox("Model", list(models.keys()), index=len(models) - 1)

    user_inputs = {}
    left, right = st.columns(2)
    for i, (field, help_text) in enumerate(FORM_FIELDS):
        info = meta["features"][field]
        column = left if i % 2 == 0 else right
        with column:
            if info["type"] == "numeric":
                user_inputs[field] = st.number_input(
                    field,
                    min_value=float(info["min"]),
                    max_value=float(info["max"]),
                    value=float(info["default"]),
                    step=1.0,
                    help=help_text,
                )
            else:
                options = info["options"]
                user_inputs[field] = st.selectbox(
                    field, options, index=options.index(info["default"]), help=help_text
                )

    if st.button("Predict", type="primary"):
        grade, raw = predict_grade(models[model_name], meta, user_inputs)
        st.metric("Predicted final grade (G3)", f"{grade:.1f} / 20")
        st.caption(f"raw model output {raw:.3f}, clipped to the valid 0-20 range")

        comparison = {
            name: round(predict_grade(m, meta, user_inputs)[0], 2)
            for name, m in models.items()
        }
        st.write("All models on this input:")
        st.table(pd.DataFrame.from_dict(comparison, orient="index", columns=["predicted G3"]))

        with st.expander("Fields filled from training defaults"):
            defaults_used = {
                name: info["default"]
                for name, info in meta["features"].items()
                if name not in user_inputs
            }
            st.json(defaults_used)


if __name__ == "__main__":
    models, meta = load_part_a()
    print("models loaded:", list(models.keys()))
    grade, raw = predict_grade(
        models["Best model: " + meta["best_model"]], meta,
        {"G1": 13, "G2": 14, "studytime": 3, "failures": 0, "absences": 4,
         "higher": "yes", "course": "math"},
    )
    print(f"predicted G3 = {grade:.2f} (raw {raw:.3f})")
