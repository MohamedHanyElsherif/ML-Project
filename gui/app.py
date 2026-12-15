import sys
import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import numpy as np
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

IMAGE_DIR = ROOT / "models" / "image"
IMAGE_OUTPUT_DIR = ROOT / "part_b_images" / "outputs"
TEXT_DIR = ROOT / "models" / "text"
st.set_page_config(page_title="ML Project", layout="centered")

@st.cache_resource
def load_model(path):
    return joblib.load(path)

def normalize_spam_prediction(prediction):
    label = str(prediction).strip().lower()
    if label in {"ham", "0", "0.0"}:
        return "HAM", "ham"
    if label in {"spam", "1", "1.0"}:
        return "SPAM", "spam"
    return str(prediction), "default"


def back_button():
    if st.button("Back to Home", key="back_" + st.session_state.page):
        st.session_state.page = "Home"
        st.rerun()

# preprocessing


def clean_messages(messages):
    cleaned = messages.str.lower()
    cleaned = cleaned.str.replace(r"<.*?>", " ", regex=True)
    cleaned = cleaned.str.replace(r"[^\w\s]", " ", regex=True)
    cleaned = cleaned.str.replace(r"\d+", " ", regex=True)
    cleaned = cleaned.apply(lambda text: " ".join(
        word for word in text.split()
        if word not in ENGLISH_STOP_WORDS or word in {"not", "no", "nor"}))
    cleaned = cleaned.str.split().str.join(" ")
    return cleaned.str.replace("'", "", regex=False).str.replace("’", "", regex=False)


def clean_text(text):
    return clean_messages(pd.Series([str(text)], dtype="str")).iloc[0]



def extract_one(image_array):
    hsv_pixels = rgb2hsv(image_array).reshape(-1, 3)
    histogram, edges = np.histogramdd(hsv_pixels, bins=(16, 4, 4), range=((0, 1), (0, 1), (0, 1)))
    colors = np.sqrt(histogram.ravel() / histogram.sum())
    shapes = hog(rgb2gray(image_array), orientations=9, pixels_per_cell=(32, 32),
                 cells_per_block=(2, 2), block_norm="L2-Hys")
    return np.concatenate([colors, shapes]).astype(np.float32)

def image_features(image):
    image = image.convert("RGB").resize((128, 128))
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    return extract_one(image_array)


# home
if "page" not in st.session_state:
    st.session_state.page = "Home"

if st.session_state.page == "Home":
    st.title("ML Project")
    st.write("Choose a task:")
    if st.button("Numerical Prediction", key="open_numerical"):
        st.session_state.page = "Numerical"
        st.rerun()
    if st.button("Image Classification", key="open_image"):
        st.session_state.page = "Image"
        st.rerun()
    if st.button("Text Classification", key="open_text"):
        st.session_state.page = "Text"
        st.rerun()

# images
elif st.session_state.page == "Image":
    st.title("Image Classification")
    back_button()
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"], key="image_uploader")
    if uploaded is not None:
        try:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, width=300)
            if st.button("Predict Image"):
                scaler = load_model(IMAGE_OUTPUT_DIR / "feature_scaler.joblib")
                pca = load_model(IMAGE_OUTPUT_DIR / "feature_pca.joblib")
                names = load_model(IMAGE_OUTPUT_DIR / "class_names.joblib")
                features = image_features(image).reshape(1, -1)
                features = pca.transform(scaler.transform(features))

                logistic = load_model(IMAGE_DIR / "image_logistic_regression_model.joblib")
                knn = load_model(IMAGE_DIR / "image_knn_model.joblib")
                st.write("Logistic Regression: " + str(names[int(logistic.predict(features)[0])]))
                st.write("KNN Classifier: " + str(names[int(knn.predict(features)[0])]))

                kmeans = load_model(IMAGE_DIR / "image_kmeans_model.joblib")
                cluster_pca = load_model(IMAGE_DIR / "image_kmeans_pca.joblib")
                mapping = load_model(IMAGE_OUTPUT_DIR / "kmeans_cluster_mapping.joblib")
                cluster = int(kmeans.predict(cluster_pca.transform(features))[0])
                st.write("K-Means: " + str(names[mapping[cluster]]))
        except Exception as error:
            st.error("Image prediction error: " + str(error))

# text
elif st.session_state.page == "Text":
    st.title("Text Classification")
    back_button()
    st.write("Enter a message to check whether it is HAM  or SPAM.")
    user_text = st.text_area(
        "Message content",
        height=190,
        placeholder="Type or paste your message here...",
        key="text_input",
    )
    if st.button("Predict Message"):
        if not user_text.strip():
            st.warning("Please enter a message first.")
        else:
            try:
                with st.spinner("Analyzing message..."):
                    # Load the saved TF-IDF vectorizer and classifiers.
                    vectorizer = load_model(TEXT_DIR / "text_tfidf_vectorizer.pkl")
                    logistic = load_model(TEXT_DIR / "text_logistic_regression.pkl")
                    svm = load_model(TEXT_DIR / "text_linear_svm.pkl")
                    # Apply the same normalization used before fitting TF-IDF.
                    x = vectorizer.transform([clean_text(user_text)])
                    pred1_raw = logistic.predict(x)[0]
                    pred2_raw = svm.predict(x)[0]
                    pred1, type1 = normalize_spam_prediction(pred1_raw)
                    pred2, type2 = normalize_spam_prediction(pred2_raw)
                st.success("Prediction completed!")
                st.subheader("Model Results")
                st.write(f"Logistic Regression: {pred1}")
                st.write(f"Linear SVM: {pred2}")
                if pred1 == pred2:
                    if type1 == "ham":
                        st.success("Both models agree: this message is HAM.")
                    elif type1 == "spam":
                        st.error("Both models agree: this message is SPAM.")
                    else:
                        st.info("Both models returned the same label.")
                else:
                    st.warning("The models disagree. Review both predictions.")
            except Exception as e:
                st.error(f"Text prediction error: {e}")


# numerical
elif st.session_state.page == "Numerical":
    st.title("Numerical Prediction")
    back_button()
    try:
        meta = json.loads((ROOT / "models" / "numerical" / "part_a_model_meta.json").read_text())
        paths = dict(meta["models"])
        paths["Best model: " + meta["best_model"]] = meta["best_model_file"]
        selected = st.selectbox("Model", list(paths), index=len(paths) - 1)
        st.caption("The other fields use training defaults.")

        fields = {
            "G1": "First grade (0-20)",
            "G2": "Second grade (0-20)",
            "studytime": "Study time: 1=<2h, 2=2-5h, 3=5-10h, 4=>10h",
            "failures": "Past class failures",
            "absences": "School absences",
            "Medu": "Mother's education: 0=none, 4=higher",
            "goout": "Going out: 1=very low, 5=very high",
            "higher": "Wants higher education",
            "schoolsup": "School support",
            "course": "Course subject",
        }
        row = {}
        for field, info in meta["features"].items():
            row[field] = info["default"]
        for field, label in fields.items():
            info = meta["features"][field]
            if info["type"] == "numeric":
                row[field] = st.number_input(
                    label, min_value=float(info["min"]), max_value=float(info["max"]),
                    value=float(info["default"]), step=1.0,
                )
            else:
                options = info["options"]
                row[field] = st.selectbox(label, options, index=options.index(info["default"]))

        if st.button("Predict"):
            data = pd.DataFrame([row])[meta["input_order"]]
            predictions = {}
            for name, path in paths.items():
                raw = float(load_model(ROOT / "models" / "numerical" / Path(path).name).predict(data)[0])
                predictions[name] = min(max(raw, meta["target"]["min"]), meta["target"]["max"])
            st.metric("Predicted final grade (G3)", f"{predictions[selected]:.1f} / 20")
            st.table(pd.DataFrame.from_dict(predictions, orient="index", columns=["predicted G3"]).round(2))
    except Exception as error:
        st.error("Numerical prediction error: " + str(error))
