#run from terminal with:  py -m streamlit run gui/app.py #

import streamlit as st
import joblib
import numpy as np

from pathlib import Path
from PIL import Image
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog
from part_a_tab import render as render_part_a


# =========================================================
# 1. PATHS
# =========================================================
BASE = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE / "models"
IMAGE_DIR = BASE / "part_b_images" / "outputs"

IMAGE_MODELS = {
    "Logistic Regression": MODELS_DIR /"image"/ "image_logistic_regression_model.joblib",
    "KNN": MODELS_DIR / "image"/ "image_knn_model.joblib",
    "K-Means": MODELS_DIR / "image"/ "image_kmeans_model.joblib",
}

TEXT_MODELS = {
    "Logistic Regression": MODELS_DIR /"text"/ "text_logistic_regression.pkl",
    "Linear SVM": MODELS_DIR / "text"/ "text_linear_svm.pkl",
}

# Models
PCA_PATH = MODELS_DIR / "image" / "image_kmeans_pca.joblib"
VECTORIZER_PATH = MODELS_DIR / "text"/ "text_tfidf_vectorizer.pkl"

# Other files stay in ImageModel/outputs
CLASS_NAMES_PATH = IMAGE_DIR / "class_names.joblib"
CLUSTER_MAPPING_PATH = IMAGE_DIR / "kmeans_cluster_mapping.joblib"
SCALER_PATH = IMAGE_DIR / "feature_scaler.joblib"
FEATURE_PCA_PATH = IMAGE_DIR / "feature_pca.joblib"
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

    # -----------------------------------------------------
    # WARM PASTEL THEME - IMAGE PAGE
    # -----------------------------------------------------

    st.markdown("""
        <style>

        /* Main page background */
        .stApp {
            background: linear-gradient(
                180deg,
                #f8eee9 0%,
                #fff9f6 55%,
                #f5e9e8 100%
            );
        }

        /* Main title */
        h1 {
            color: #477f80 !important;
            font-family: sans-serif;
            font-weight: 800 !important;
        }

        h2, h3 {
            color: #a85e79 !important;
            font-weight: 700 !important;
        }

        /* Information banner */
        .image-info {
            background: linear-gradient(
                120deg,
                #eeb5c5,
                #f5c9b8,
                #edc0cf
            );
            border-radius: 22px;
            padding: 30px;
            margin: 15px 0 20px 0;
            box-shadow: 0 5px 15px rgba(150, 85, 105, 0.13);
            text-align: center;
            border: 1px solid #dfa5b6;
        }

        .image-info h3 {
            color: #914b68 !important;
            font-size: 27px;
            font-weight: 800;
            margin-bottom: 12px;
        }

        .image-info p {
            color: #704752 !important;
            font-size: 16px;
            line-height: 1.8;
            margin: 0 auto;
            max-width: 750px;
        }

        /* Section headings */
        .section-heading {
            color: #477f80;
            font-size: 21px;
            font-weight: 800;
            margin: 22px 0 8px 0;
        }

        /* Upload area */
        div[data-testid="stFileUploader"] {
            background: #fcebed;
            border: 2px solid #d99bad;
            border-radius: 18px;
            padding: 18px;
            box-shadow: 0 4px 12px rgba(150, 85, 105, 0.07);
        }

        div[data-testid="stFileUploader"] section {
            background: transparent;
        }

        div[data-testid="stFileUploader"] button {
            background: #c9829b !important;
            color: white !important;
            border: none !important;
            border-radius: 12px !important;
            font-weight: 700 !important;
        }

        /* Buttons */
        .stButton > button {
            background: linear-gradient(
                90deg,
                #c9829b,
                #d99a83
            ) !important;
            color: white !important;
            border: none !important;
            border-radius: 14px !important;
            padding: 12px 20px !important;
            font-weight: 800 !important;
            transition: 0.3s ease;
        }

        .stButton > button:hover {
            background: linear-gradient(
                90deg,
                #b96e89,
                #c98570
            ) !important;
            transform: translateY(-2px);
            box-shadow: 0 5px 12px rgba(150, 85, 105, 0.22);
        }

        /* Image preview */
        div[data-testid="stImage"] {
            background: #ffffff;
            padding: 12px;
            border-radius: 20px;
            border: 1px solid #dfb7bd;
            box-shadow: 0 5px 15px rgba(130, 90, 90, 0.10);
        }

        /* Prediction cards */
        .result-card {
            background: linear-gradient(
                145deg,
                #ffffff,
                #f9e6eb
            );
            border: 1px solid #dfb2c0;
            border-radius: 20px;
            padding: 25px 12px;
            text-align: center;
            min-height: 125px;
            box-shadow: 0 5px 15px rgba(150, 85, 105, 0.12);
        }

        .result-card h4 {
            color: #477f80;
            font-size: 15px;
            font-weight: 750;
            margin: 0 0 15px 0;
        }

        .result-card p {
            color: #a85e79;
            font-size: 20px;
            font-weight: 800;
            margin: 0;
        }

        /* Alerts */
        div[data-testid="stAlert"] {
            border-radius: 15px;
        }

        /* Captions */
        .stCaption {
            color: #85636b !important;
        }

        </style>
    """, unsafe_allow_html=True)

    # -----------------------------------------------------
    # INTRODUCTION
    # -----------------------------------------------------

    st.markdown("""
        <div class="image-info">
            <h3>🌸 Image Classification </h3>
            <p>
                Upload your flower image and discover its predicted
                class using three different machine learning models.
                Compare their results in one place!
            </p>
        </div>
    """, unsafe_allow_html=True)

    # -----------------------------------------------------
    # BACK TO HOME BUTTON - BELOW INTRODUCTION
    # -----------------------------------------------------

    st.markdown(
        "<div style='height: 10px;'></div>",
        unsafe_allow_html=True
    )

    render_back_button()

    st.markdown(
        "<div style='height: 20px;'></div>",
        unsafe_allow_html=True
    )

    # -----------------------------------------------------
    # IMAGE UPLOAD
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-heading"> Upload Your Image</div>',
        unsafe_allow_html=True
    )

    st.caption("Choose a JPG or PNG image to get started.")

    uploaded = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        key="image_uploader",
    )

    # -----------------------------------------------------
    # IMAGE PREVIEW AND PREDICTION
    # -----------------------------------------------------

    if uploaded is not None:

        try:
            image = Image.open(uploaded).convert("RGB")

            st.markdown(
                '<div class="section-heading"> Image Preview</div>',
                unsafe_allow_html=True
            )

            col1, col2, col3 = st.columns([1, 2, 1])

            with col2:
                st.image(
                    image,
                    caption="Your Uploaded Image",
                    use_container_width=True,
                )

            st.markdown("<br>", unsafe_allow_html=True)

            # -------------------------------------------------
            # PREDICTION
            # -------------------------------------------------

            if st.button(" Analyze Image", use_container_width=True):

                with st.spinner("Analyzing your image..."):

                    # Load saved models and preprocessing objects
                    models = {
                        name: load_model(str(path))
                        for name, path in IMAGE_MODELS.items()
                    }

                    scaler = load_model(str(SCALER_PATH))
                    feature_pca = load_model(str(FEATURE_PCA_PATH))
                    kmeans_pca = load_model(str(PCA_PATH))
                    cluster_to_class = load_model(str(CLUSTER_MAPPING_PATH))
                    class_names = load_model(str(CLASS_NAMES_PATH))

                    # Feature extraction and preprocessing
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

                    # K-Means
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

                # -------------------------------------------------
                # RESULTS
                # -------------------------------------------------

                st.success(" Prediction completed successfully!")

                st.markdown(
                    '<div class="section-heading"> Model Results</div>',
                    unsafe_allow_html=True
                )

                c1, c2, c3 = st.columns(3)

                results = [
                    (c1, "Logistic Regression", pred1),
                    (c2, "KNN Classifier", pred2),
                    (c3, "K-Means", pred3),
                ]

                for col, model_name, prediction in results:

                    with col:
                        st.markdown(f"""
                            <div class="result-card">
                                <h4>{model_name}</h4>
                                <p>{prediction}</p>
                            </div>
                        """, unsafe_allow_html=True)

                # -------------------------------------------------
                # MODEL AGREEMENT
                # -------------------------------------------------

                predictions = [str(pred1), str(pred2), str(pred3)]

                st.markdown("<br>", unsafe_allow_html=True)

                if predictions[0] == predictions[1] == predictions[2]:

                    st.success(
                        " All three models agree on the prediction!"
                    )

                else:

                    st.info(
                        " The models returned different predictions. "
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

    render_part_a()