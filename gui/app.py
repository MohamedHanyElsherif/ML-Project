# run from terminal with:  py -m streamlit run gui/app.py

import base64
from html import escape
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from PIL import Image
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog

from part_a_tab import render as render_part_a

# ---------- Paths ----------
BASE = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE / "models"
IMAGE_DIR = BASE / "part_b_images" / "outputs"

IMAGE_MODELS = {
    "Logistic Regression": MODELS_DIR / "image" / "image_logistic_regression_model.joblib",
    "KNN": MODELS_DIR / "image" / "image_knn_model.joblib",
    "K-Means": MODELS_DIR / "image" / "image_kmeans_model.joblib",
}
TEXT_MODELS = {
    "Logistic Regression": MODELS_DIR / "text" / "text_logistic_regression.pkl",
    "Linear SVM": MODELS_DIR / "text" / "text_linear_svm.pkl",
}
PCA_PATH = MODELS_DIR / "image" / "image_kmeans_pca.joblib"
VECTORIZER_PATH = MODELS_DIR / "text" / "text_tfidf_vectorizer.pkl"
CLASS_NAMES_PATH = IMAGE_DIR / "class_names.joblib"
CLUSTER_MAPPING_PATH = IMAGE_DIR / "kmeans_cluster_mapping.joblib"
SCALER_PATH = IMAGE_DIR / "feature_scaler.joblib"
FEATURE_PCA_PATH = IMAGE_DIR / "feature_pca.joblib"

# ---------- Page settings and design (one theme for every page) ----------
st.set_page_config(page_title="ML Project", page_icon="🤖", layout="centered")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
    :root { --navy:#14213D; --wine:#FFE8A3; --beige:#FFFFFF; --steel:#14213D; --bg:#F6F7F9; }
    .stApp { background:var(--bg); color:var(--navy); }
    .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label { font-family:'Inter',sans-serif; }
    [data-testid="stHeader"] { background:var(--navy); }
    [data-testid="stHeader"] button, [data-testid="stHeader"] svg,
    [data-testid="stExpandSidebarButton"] * { color:white !important; }
    [data-testid="stSidebar"] { background:var(--navy); }
    [data-testid="stSidebar"] h2 { color:white; }
    [data-testid="stSidebar"] .stButton button { background:transparent; }
    [data-testid="stSidebar"] .stButton button[kind="primary"],
    [data-testid="stSidebar"] .stButton button:hover { background:var(--wine); }
    .block-container { max-width:940px; padding-top:4.5rem; padding-bottom:3rem; }
    .hero { background:var(--navy); border-radius:20px; border-left:10px solid var(--wine);
        padding:36px 32px; margin-bottom:30px; }
    .hero small { color:var(--wine); font-size:14px; }
    .hero h1 { color:white; font-size:42px; font-weight:800; margin:6px 0 0; padding:0; }
    .stApp .hero p { color:#F6F7F9; margin:8px 0 0; }
    .card { background:var(--beige); border-radius:18px; border-bottom:6px solid var(--navy); padding:24px 20px;
        min-height:270px; margin-bottom:6px; transition:transform .25s, box-shadow .25s, border-color .25s; }
    .card img { width:54px; height:54px; padding:11px; border-radius:14px; margin-bottom:18px; background:var(--bg); }
    .card h3 { font-size:19px; font-weight:800; padding:0; margin:0 0 8px; color:var(--navy); }
    .stApp .card p { color:var(--navy); font-size:14px; margin:0; }
    .stApp .card p.tags { font-size:12px; margin-top:16px; border-top:1px solid var(--navy); padding-top:12px; }
    [data-testid="stColumn"]:hover .card, [data-testid="column"]:hover .card {
        transform:translateY(-6px); border-bottom-color:var(--wine); box-shadow:0 14px 28px rgba(24,38,61,.18); }
    [data-testid="stForm"], [data-testid="stFileUploader"] {
        background:white; border:1px solid #E3E7EE; border-radius:16px; padding:18px; }
    .stButton button, .stFormSubmitButton button {
        min-height:46px; border:none; border-radius:12px; background:var(--navy); }
    .stButton button p, .stFormSubmitButton button p { color:white; font-weight:600; }
    .stButton button:hover, .stFormSubmitButton button:hover { background:var(--wine); }
    .result-card { background:var(--beige); border:2px solid var(--wine); border-radius:16px; padding:8px; text-align:center; margin-bottom:10px; }
    .result-title { color:var(--navy); font-size:13px; padding:6px; }
    .result-value { background:white; border-radius:10px; padding:12px 6px; font-size:23px;
        font-weight:800; overflow-wrap:anywhere; }
    @media (prefers-reduced-motion: reduce) { * { transition:none !important; } }
    section[data-testid="stSidebar"]:not([data-collapsed="true"]):not([aria-expanded="false"]) { width:150px !important; min-width:150px !important; max-width:150px !important; }
    [data-testid="stSidebar"] h2 { white-space:nowrap; font-size:15px !important; padding:0 0 14px; border-bottom:3px solid var(--wine); margin-bottom:12px; }
    [data-testid="stSidebar"] .stButton button { justify-content:flex-start; min-height:42px; padding:8px 14px; }
    [data-testid="stSidebar"] .stButton button > div { justify-content:flex-start; }
    [data-testid="stSidebar"] .stButton button p { font-size:14px; text-align:left; }
    [data-testid="stSidebar"] .stButton button[kind="primary"] p,
    [data-testid="stSidebar"] .stButton button:hover p,
    .stButton button:hover p, .stFormSubmitButton button:hover p { color:var(--navy); }
    [data-testid="stSidebarUserContent"] { padding-left:12px !important; padding-right:12px !important; }
    [data-testid="stSidebar"] .stButton button p { white-space:nowrap; }
    [data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] * { color:white !important; }
    .card { border:1px solid #E3E7EE; border-bottom:6px solid var(--wine); }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Helpers ----------
@st.cache_resource
def load_model(path_string):
    """Load a saved model once and reuse it across reruns."""
    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(f"Saved file not found: {path}")
    return joblib.load(path)


def get_class_label(prediction, class_names):
    """Convert an image model's encoded class into its saved class name."""
    if isinstance(class_names, dict):
        return str(class_names.get(prediction, class_names.get(str(prediction), prediction)))
    if isinstance(class_names, (list, tuple, np.ndarray)):
        try:
            index = int(prediction)
            if 0 <= index < len(class_names):
                return str(class_names[index])
        except (ValueError, TypeError):
            pass
    return str(prediction)


def image_features(image):
    """HSV color histogram + HOG shape features, same as training."""
    image_array = np.asarray(image.resize((128, 128)), dtype=np.float32) / 255.0
    histogram, _ = np.histogramdd(
        rgb2hsv(image_array).reshape(-1, 3),
        bins=(16, 4, 4),
        range=((0, 1), (0, 1), (0, 1)),
    )
    color_features = np.sqrt(histogram.ravel() / histogram.sum())
    shape_features = hog(
        rgb2gray(image_array),
        orientations=9,
        pixels_per_cell=(32, 32),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )
    features = np.concatenate((color_features, shape_features))
    return features.astype(np.float32).reshape(1, -1)


def normalize_spam_prediction(prediction):
    """Map model output to HAM/SPAM (assumes 0 = HAM, 1 = SPAM)."""
    label = str(prediction).strip().lower()
    if label in {"ham", "0", "0.0"}:
        return "HAM", "ham"
    if label in {"spam", "1", "1.0"}:
        return "SPAM", "spam"
    return str(prediction), "default"


def show_result(name, prediction, result_type="default"):
    color = {"ham": "#15803D", "spam": "#B91C1C"}.get(result_type, "#14213D")
    st.markdown(
        f'<div class="result-card"><div class="result-title">{escape(name)}</div>'
        f'<div class="result-value" style="color:{color}">{escape(str(prediction))}</div></div>',
        unsafe_allow_html=True,
    )


def go_to(page):
    st.session_state.page = page


def icon(shapes, color):
    """Small line icon, embedded as an image."""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
           f'stroke="{color}" stroke-width="1.4" stroke-linecap="round" '
           f'stroke-linejoin="round">{shapes}</svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def page_header(title, description):
    st.title(title)
    st.write(description)


if "page" not in st.session_state:
    st.session_state.page = "home"

with st.sidebar:
    st.header("ML Project")
    for key, label in [("home", "Home"), ("image", "Images"),
                       ("text", "Text"), ("grade", "Grades")]:
        st.button(label, key=f"nav_{key}", on_click=go_to, args=(key,), use_container_width=True,
                  type="primary" if st.session_state.page == key else "secondary")

if st.session_state.page == "home":
    st.markdown(
'<div class="hero"><small>Machine learning workspace</small><h1>ML Project</h1>'
"<p>Images, messages and student grades, predicted in one place.</p></div>",
        unsafe_allow_html=True,
    )
    st.subheader("Choose a task")
    st.caption("Select a module to get started.")
    cards = [
        ("image", "Image classification", "Classify an uploaded image using three trained models.",
         "Open flower classifier",
         '<rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="9" cy="10" r="1.8"/>'
         '<path d="M4 18l5-5 4 4 3-3 4 4"/>'),
        ("text", "Text classification", "Check whether a message is HAM or SPAM.",
         "Open text classifier",
         '<rect x="3" y="5" width="18" height="14" rx="3"/><path d="M4 7l8 6 8-6"/>'),
        ("grade", "Numerical prediction", "Predict a student's final grade.",
         "Open predictor",
         '<path d="M4 20V11M10 20V4M16 20v-7M22 20H2"/>'),
    ]
    tags = {"image": "Logistic Regression, KNN, K-Means", "text": "TF-IDF, Logistic Regression, Linear SVM", "grade": "Regression models"}
    columns = st.columns(3, gap="medium")
    for column, (page, title, text, action, shapes) in zip(columns, cards):
        with column:
            st.markdown(
                f'<div class="card"><img src="{icon(shapes, "#14213D")}" alt="">'
                f"<h3>{title}</h3><p>{text}</p>"
                f'<p class="tags">{tags[page]}</p></div>',
                unsafe_allow_html=True,
            )
            st.button(action, key=page, on_click=go_to, args=(page,), use_container_width=True)

# ---------- Image classification ----------
elif st.session_state.page == "image":
    page_header("Flower classification",
                "Upload a flower photo and compare three models.")
    uploaded = st.file_uploader("Choose a JPG or PNG image", type=["jpg", "jpeg", "png"])

    if uploaded is not None:
        try:
            image = Image.open(uploaded).convert("RGB")
            _, middle, _ = st.columns([1, 2, 1])
            with middle:
                st.image(image, caption="Your photo", use_container_width=True)

            if st.button("Analyze image", use_container_width=True):
                with st.spinner("Analyzing your image..."):
                    models = {n: load_model(str(p)) for n, p in IMAGE_MODELS.items()}
                    scaler = load_model(str(SCALER_PATH))
                    feature_pca = load_model(str(FEATURE_PCA_PATH))
                    kmeans_pca = load_model(str(PCA_PATH))
                    cluster_to_class = load_model(str(CLUSTER_MAPPING_PATH))
                    class_names = load_model(str(CLASS_NAMES_PATH))

                    features = feature_pca.transform(scaler.transform(image_features(image)))
                    pred1 = get_class_label(
                        models["Logistic Regression"].predict(features)[0], class_names)
                    pred2 = get_class_label(models["KNN"].predict(features)[0], class_names)

                    cluster = int(models["K-Means"].predict(kmeans_pca.transform(features))[0])
                    class_index = cluster_to_class.get(cluster, cluster_to_class.get(str(cluster)))
                    pred3 = (f"Cluster {cluster}" if class_index is None
                             else get_class_label(class_index, class_names))

                st.subheader("Model results")
                results = [("Logistic Regression", pred1), ("KNN", pred2), ("K-Means", pred3)]
                for column, (name, prediction) in zip(st.columns(3), results):
                    with column:
                        show_result(name, prediction)

                if pred1 == pred2 == pred3:
                    st.success("All three models agree.")
                else:
                    st.info("The models disagree. Compare their results above.")
        except Exception as e:
            st.error(f"Image prediction error: {e}")

# ---------- Text classification ----------
elif st.session_state.page == "text":
    page_header("Spam check",
                "Paste a message to see whether it is HAM or SPAM.")
    user_text = st.text_area(
        "Message", height=190, placeholder="Type or paste your message here...")
    st.caption(f"{len(user_text)} characters")

    if st.button("Check message", use_container_width=True):
        if not user_text.strip():
            st.warning("Please enter a message first.")
        else:
            try:
                with st.spinner("Analyzing message..."):
                    x = load_model(str(VECTORIZER_PATH)).transform([user_text])
                    results = {
                        name: normalize_spam_prediction(load_model(str(path)).predict(x)[0])
                        for name, path in TEXT_MODELS.items()
                    }

                st.subheader("Model results")
                for column, (name, (label, kind)) in zip(st.columns(2), results.items()):
                    with column:
                        show_result(name, label, kind)

                labels = {label for label, _ in results.values()}
                if len(labels) == 1:
                    st.info(f"Both models agree: {labels.pop()}.")
                else:
                    st.warning("The models disagree. Review both predictions.")
            except Exception as e:
                st.error(f"Text prediction error: {e}")

# ---------- Numerical prediction ----------
elif st.session_state.page == "grade":
    page_header("Student grade prediction",
                "Fill in the details, then predict the final grade.")
    try:
        render_part_a()
    except Exception as e:
        st.error(f"Grade prediction error: {e}")