import streamlit as st
import joblib
import numpy as np

from pathlib import Path
from PIL import Image
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog


# =========================================================
# 1. PATHS
# =========================================================

BASE = Path(__file__).resolve().parent.parent

IMAGE_DIR = BASE / "ImageModel" / "outputs"
TEXT_DIR = BASE / "TextModel"

IMAGE_MODELS = {
    "Logistic Regression": IMAGE_DIR / "logistic_regression_model.joblib",
    "KNN": IMAGE_DIR / "knn_model.joblib",
    "K-Means": IMAGE_DIR / "kmeans_model.joblib",
}

TEXT_MODELS = {
    "Logistic Regression": TEXT_DIR / "logistic_regression.pkl",
    "Linear SVM": TEXT_DIR / "linear_svm.pkl",
}

CLASS_NAMES_PATH = IMAGE_DIR / "class_names.joblib"
CLUSTER_MAPPING_PATH = IMAGE_DIR / "kmeans_cluster_mapping.joblib"
PCA_PATH = IMAGE_DIR / "kmeans_pca.joblib"
SCALER_PATH = IMAGE_DIR / "feature_scaler.joblib"
FEATURE_PCA_PATH = IMAGE_DIR / "feature_pca.joblib"
VECTORIZER_PATH = TEXT_DIR / "tfidf_vectorizer.pkl"


# =========================================================
# 2. PAGE SETTINGS
# =========================================================

st.set_page_config(
    page_title="ML Project",
    page_icon="🤖",
    layout="centered",
)


# =========================================================
# 3. CUSTOM DESIGN
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root { --navy:#17243A; --blue:#344D73; --muted:#64748B; --line:#E2E8F0; }
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp {
        background: radial-gradient(circle at 8% 5%, rgba(102,130,177,.14), transparent 28%),
                    radial-gradient(circle at 95% 18%, rgba(183,198,222,.28), transparent 25%),
                    #F4F6FB;
        color: var(--navy);
    }
    .block-container { max-width: 940px; padding-top: 2rem; padding-bottom: 3.5rem; }
    h1, h2, h3 { color: var(--navy); letter-spacing: -.035em; }
    h1 { font-weight: 800; }
    .hero {
        position: relative; overflow: hidden; padding: 30px 28px; border-radius: 24px;
        background: linear-gradient(120deg, #17243A 0%, #253858 58%, #49658D 100%);
        color: white; box-shadow: 0 18px 45px rgba(23,36,58,.17);
        animation: riseIn .65s ease both; margin-bottom: 28px;
    }
    .hero:after { content:''; position:absolute; width:230px; height:230px; right:-65px; top:-105px;
        border:1px solid rgba(255,255,255,.18); border-radius:50%;
        box-shadow:0 0 0 24px rgba(255,255,255,.04), 0 0 0 50px rgba(255,255,255,.035); }
    .hero-kicker { color:#C9D6E8; font-size:11px; font-weight:700; letter-spacing:.17em; text-transform:uppercase; }
    .hero-title { color:white; font-size:32px; font-weight:800; margin:8px 0 5px; letter-spacing:-.04em; }
    .hero-sub { color:#D6DFEC; font-size:14px; margin:0; }
    .section-eyebrow { color:#71819A; font-size:11px; font-weight:800; letter-spacing:.14em; text-transform:uppercase; margin: 4px 0 8px; }
    .stButton button {
        min-height: 49px; border-radius: 13px; border: 1px solid #D7DFEA;
        background: linear-gradient(135deg, #253858, #344D73); color: white;
        font-size: 14px; font-weight: 700; transition: all .22s ease;
        box-shadow: 0 5px 14px rgba(37,56,88,.10);
    }
    .stButton button:hover { transform: translateY(-2px); background:linear-gradient(135deg,#344D73,#49658D);
        color:white; border-color:#49658D; box-shadow:0 10px 22px rgba(37,56,88,.18); }
    .stButton button:active { transform: translateY(0) scale(.99); }
    .stTextArea textarea { border-radius: 14px; border:1px solid #D7DFEA; background:#FFFFFF;
        transition:all .2s ease; }
    .stTextArea textarea:focus { border-color:#49658D; box-shadow:0 0 0 3px rgba(73,101,141,.12); }
    [data-testid="stFileUploader"] { background:rgba(255,255,255,.72); border:1px dashed #B9C7D9;
        border-radius:16px; padding:10px; }
    .result-card {
        background:rgba(255,255,255,.92); border:1px solid #E2E8F0; padding:22px 16px;
        border-radius:17px; text-align:center; min-height:112px; margin-bottom:10px;
        box-shadow:0 8px 24px rgba(23,36,58,.055); animation: riseIn .45s ease both;
        transition:transform .2s ease, box-shadow .2s ease;
    }
    .result-card:hover { transform:translateY(-3px); box-shadow:0 13px 28px rgba(23,36,58,.10); }
    .result-title { color:#71819A; font-size:11px; font-weight:800; letter-spacing:.09em; text-transform:uppercase; }
    .result-value { color:var(--navy); font-size:21px; font-weight:800; margin-top:13px; overflow-wrap:anywhere; }
    .info-panel { background:rgba(255,255,255,.78); border:1px solid #E2E8F0; border-radius:17px;
        padding:18px 20px; color:#52627A; animation:riseIn .5s ease both; }
    .tiny-note { color:#8290A4; font-size:12px; }
    div[data-testid="stProgress"] > div > div { background:linear-gradient(90deg,#344D73,#8299BA); }
    @keyframes riseIn { from { opacity:0; transform:translateY(12px); } to { opacity:1; transform:translateY(0); } }
    @media (prefers-reduced-motion: reduce) { *, *:before, *:after { animation:none !important; transition:none !important; } }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 4. CACHED MODEL LOADING
# =========================================================

@st.cache_resource
def load_model(path_string):
    """Load a saved model once and reuse it across Streamlit reruns."""
    path = Path(path_string)

    if not path.exists():
        raise FileNotFoundError(f"Saved file not found: {path}")

    return joblib.load(path)


# =========================================================
# 5. HELPER FUNCTIONS
# =========================================================

def get_class_label(prediction, class_names):
    """Convert an image model's encoded class into its saved class name."""
    if class_names is None:
        return str(prediction)

    if isinstance(class_names, dict):
        return str(
            class_names.get(
                prediction,
                class_names.get(str(prediction), prediction),
            )
        )

    if isinstance(class_names, (list, tuple, np.ndarray)):
        try:
            index = int(prediction)
            if 0 <= index < len(class_names):
                return str(class_names[index])
        except (ValueError, TypeError):
            pass

    return str(prediction)


def image_features(image):
    """
    Extract the same image features used by the current image pipeline:
    HSV color histogram + HOG shape features.
    """
    image = image.resize((128, 128))
    image_array = np.asarray(image, dtype=np.float32) / 255.0

    hsv_pixels = rgb2hsv(image_array).reshape(-1, 3)

    histogram, _ = np.histogramdd(
        hsv_pixels,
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


def show_result(name, prediction, result_type="default"):
    """Display a consistent result card."""
    color = "#17243A"

    if result_type == "ham":
        color = "#15803D"
    elif result_type == "spam":
        color = "#DC2626"

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-title">{name}</div>
            <div class="result-value" style="color:{color};">
                {prediction}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def normalize_spam_prediction(prediction):
    """
    Convert common text-classification outputs to HAM/SPAM labels.

    Assumption for numeric labels:
      0 = HAM
      1 = SPAM

    If your training notebook used the opposite encoding, change this
    mapping to match the training labels.
    """
    label = str(prediction).strip().lower()

    if label in {"ham", "0", "0.0"}:
        return "HAM", "ham"

    if label in {"spam", "1", "1.0"}:
        return "SPAM", "spam"

    # Keep any unexpected model output visible instead of guessing.
    return str(prediction), "default"


def go_back():
    st.session_state.page = "Home"


def render_back_button():
    if st.button("← Back to Home", key=f"back_{st.session_state.page}"):
        go_back()
        st.rerun()


# =========================================================
# 6. SESSION STATE
# =========================================================

if "page" not in st.session_state:
    st.session_state.page = "Home"

if "text_input" not in st.session_state:
    st.session_state.text_input = ""


# =========================================================
# 7. HOME PAGE
# =========================================================

if st.session_state.page == "Home":

    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">Machine Learning Workspace</div>
            <div class="hero-title">ML Project</div>
            <p class="hero-sub">Explore your trained models.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-eyebrow">Workspace</div>', unsafe_allow_html=True)
    st.subheader("Choose a classification task")
    st.caption("Select a module to get started.")

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        with st.container(border=True):
            st.markdown("### 🖼️ Image Classification")
            st.caption("Classify an uploaded image using three trained models.")
            if st.button("Open image classifier  →", key="open_image", use_container_width=True):
                st.session_state.page = "Image"
                st.rerun()
        with st.container(border=True):
            st.markdown("### 📊 Numerical Prediction")
            st.caption("A dedicated space for the numerical prediction module.")
            if st.button("Explore module  →", key="open_numerical", use_container_width=True):
                st.session_state.page = "Numerical"
                st.rerun()

    with col2:
        with st.container(border=True):
            st.markdown("### 📝 Text Classification")
            st.caption("Check whether a message is HAM or SPAM.")
            if st.button("Open text classifier  →", key="open_text", use_container_width=True):
                st.session_state.page = "Text"
                st.rerun()
 

    st.markdown("<br>", unsafe_allow_html=True)


# =========================================================
# 8. IMAGE CLASSIFICATION
# =========================================================

elif st.session_state.page == "Image":

    st.title("🖼️ Image Classification")
    render_back_button()

    st.markdown(
        '<div class="info-panel"><strong style="color:#253858;">Image analyzer</strong><br><span>Upload an image and compare predictions from Logistic Regression, KNN, and K-Means.</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="image_uploader",
    )

    if uploaded is not None:
        try:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption="Uploaded Image", width=300)

            if st.button("Predict Image", use_container_width=True):
                with st.spinner("Analyzing image..."):

                    # Load saved models and preprocessing objects.
                    # Streamlit cache prevents repeated disk loading.
                    models = {
                        name: load_model(str(path))
                        for name, path in IMAGE_MODELS.items()
                    }

                    scaler = load_model(str(SCALER_PATH))
                    feature_pca = load_model(str(FEATURE_PCA_PATH))
                    kmeans_pca = load_model(str(PCA_PATH))
                    cluster_to_class = load_model(str(CLUSTER_MAPPING_PATH))
                    class_names = load_model(str(CLASS_NAMES_PATH))

                    # Keep the existing feature extraction and preprocessing.
                    raw_features = image_features(image)
                    scaled_features = scaler.transform(raw_features)
                    model_features = feature_pca.transform(scaled_features)

                    # Logistic Regression
                    pred1 = models["Logistic Regression"].predict(
                        model_features
                    )[0]
                    pred1 = get_class_label(pred1, class_names)

                    # KNN
                    pred2 = models["KNN"].predict(model_features)[0]
                    pred2 = get_class_label(pred2, class_names)

                    # K-Means: model features -> K-Means PCA -> cluster
                    kmeans_features = kmeans_pca.transform(model_features)
                    cluster = int(
                        models["K-Means"].predict(kmeans_features)[0]
                    )

                    class_index = cluster_to_class.get(
                        cluster,
                        cluster_to_class.get(str(cluster)),
                    )

                    if class_index is None:
                        pred3 = f"Cluster {cluster}"
                    else:
                        pred3 = get_class_label(class_index, class_names)

                st.success("Prediction completed!")
                st.subheader("Model Results")

                c1, c2, c3 = st.columns(3)

                with c1:
                    show_result("Logistic Regression", pred1)

                with c2:
                    show_result("KNN Classifier", pred2)

                with c3:
                    show_result("K-Means", pred3)

                predictions = [str(pred1), str(pred2), str(pred3)]

                if predictions[0] == predictions[1] == predictions[2]:
                    st.success("All three models agree on the prediction.")
                else:
                    st.info(
                        "The models returned different predictions. "
                        "Compare their results above."
                    )

        except Exception as e:
            st.error(f"Image prediction error: {e}")


# =========================================================
# 9. TEXT CLASSIFICATION
# =========================================================

elif st.session_state.page == "Text":

    st.title("📝 Text Classification")
    render_back_button()

    st.write(
        "Enter a message to check whether it is HAM  or SPAM."
    )


    st.markdown("<br>", unsafe_allow_html=True)

    user_text = st.text_area(
        "Message content",
        height=190,
        placeholder="Type or paste your message here...",
        key="text_input",
    )
    st.markdown(
        f'<p class="tiny-note" style="text-align:right">{len(user_text)} characters</p>',
        unsafe_allow_html=True,
    )

    if st.button("Predict Message", use_container_width=True):

        if not user_text.strip():
            st.warning("Please enter a message first.")

        else:
            try:
                with st.spinner("Analyzing message..."):

                    # Load the saved TF-IDF vectorizer and classifiers.
                    vectorizer = load_model(str(VECTORIZER_PATH))
                    logistic = load_model(
                        str(TEXT_MODELS["Logistic Regression"])
                    )
                    svm = load_model(str(TEXT_MODELS["Linear SVM"]))

                    # Use the saved vectorizer exactly as trained.
                    x = vectorizer.transform([user_text])

                    pred1_raw = logistic.predict(x)[0]
                    pred2_raw = svm.predict(x)[0]

                    pred1, type1 = normalize_spam_prediction(pred1_raw)
                    pred2, type2 = normalize_spam_prediction(pred2_raw)

                st.success("Prediction completed!")
                st.subheader("Model Results")

                c1, c2 = st.columns(2)

                with c1:
                    show_result(
                        "Logistic Regression",
                        pred1,
                        type1,
                    )

                with c2:
                    show_result(
                        "Linear SVM",
                        pred2,
                        type2,
                    )

                if pred1 == pred2:
                    if type1 == "ham":
                        st.success("Both models agree: this message is HAM.")
                    elif type1 == "spam":
                        st.error("Both models agree: this message is SPAM.")
                    else:
                        st.info("Both models returned the same label.")
                else:
                    st.warning(
                        "The models disagree. Review both predictions."
                    )

            except Exception as e:
                st.error(f"Text prediction error: {e}")


# =========================================================
# 10. NUMERICAL PREDICTION
# =========================================================

elif st.session_state.page == "Numerical":

    st.title("📊 Numerical Prediction")
    render_back_button()

    st.markdown(
        """
        <div class="result-card" style="padding: 38px 20px;">
            <div style="font-size: 48px;">📈</div>
            <h3 style="color:#17243A;">Numerical Prediction</h3>
            <p style="color:#64748B; line-height:1.7;">
                This section is reserved for numerical machine learning
                models. It will be connected when the numerical models
                and their preprocessing files are ready.
            </p>
            <p style="color:#64748B; font-size:14px; font-weight:600;">
                Coming Soon
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
