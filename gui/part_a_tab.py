"""Streamlit form and prediction helpers for the saved grade models."""

import json
from pathlib import Path

import joblib
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_DIR / "models" / "numerical"

# The fields the user fills in: (column name, label shown, extra help).
# Everything else comes from the defaults stored in the metadata.
FORM_FIELDS = [
    ("G1", "First period grade", "Out of 20"),
    ("G2", "Second period grade", "Out of 20"),
    ("studytime", "Weekly study time", "1 = under 2h, 2 = 2-5h, 3 = 5-10h, 4 = over 10h"),
    ("failures", "Past class failures", None),
    ("absences", "School absences", None),
    ("Medu", "Mother's education", "0 = none, 4 = higher education"),
    ("goout", "Going out with friends", "1 = very low, 5 = very high"),
    ("higher", "Wants higher education", None),
    ("schoolsup", "Extra school support", None),
    ("course", "Course", None),
]


def load_part_a():
    """Return {model name: fitted pipeline} and the metadata dictionary."""
    meta = json.loads((MODELS_DIR / "part_a_model_meta.json").read_text(encoding="utf-8"))
    models = {
        name: joblib.load(MODELS_DIR / Path(path).name)
        for name, path in meta["models"].items()
    }
    models["Best model: " + meta["best_model"]] = joblib.load(
        MODELS_DIR / Path(meta["best_model_file"]).name
    )
    return models, meta


def predict_grade(model, meta, user_inputs):
    """Predict G3. Missing fields use training defaults; result is clipped to the valid range."""
    row = {name: info["default"] for name, info in meta["features"].items()}
    row.update(user_inputs)
    X_one = pd.DataFrame([row])[meta["input_order"]]
    raw = float(model.predict(X_one)[0])
    return min(max(raw, meta["target"]["min"]), meta["target"]["max"]), raw


def render():
    """Draw the grade prediction page. Called from the team's main Streamlit app."""
    import streamlit as st

    models, meta = st.cache_resource(load_part_a)()

    with st.form("grade_form"):
        model_name = st.selectbox("Model", list(models.keys()), index=len(models) - 1)

        user_inputs = {}
        columns = st.columns(2)
        for i, (field, label, help_text) in enumerate(FORM_FIELDS):
            info = meta["features"][field]
            with columns[i % 2]:
                if info["type"] == "numeric":
                    user_inputs[field] = st.number_input(
                        label,
                        min_value=float(info["min"]),
                        max_value=float(info["max"]),
                        value=float(info["default"]),
                        step=1.0,
                        format="%g",
                        help=help_text,
                    )
                else:
                    options = info["options"]
                    user_inputs[field] = st.selectbox(
                        label, options, index=options.index(info["default"]), help=help_text
                    )

        submitted = st.form_submit_button("Predict grade", use_container_width=True)

    if submitted:
        grade, raw = predict_grade(models[model_name], meta, user_inputs)
        st.metric("Predicted final grade", f"{grade:.1f} / 20")
        st.progress(min(max(grade / 20, 0.0), 1.0))

        st.write("All models on the same input:")
        comparison = {
            name: round(predict_grade(m, meta, user_inputs)[0], 2)
            for name, m in models.items()
        }
        chart = pd.DataFrame.from_dict(comparison, orient="index", columns=["Predicted grade"])
        st.bar_chart(chart, color="#14213D")
        st.table(chart)

        with st.expander("Technical details"):
            st.caption(
                f"{meta['dataset']}, target {meta['target']['name']}. "
                f"{meta['best_model']} test R2 = "
                f"{meta['test_metrics'][meta['best_model']]['R2']:.3f}. "
                f"Raw output {raw:.3f}."
            )
            st.write("Values filled from training defaults:")
            st.json({
                name: info["default"]
                for name, info in meta["features"].items()
                if name not in user_inputs
            })