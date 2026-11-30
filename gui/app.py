
import streamlit as st
import joblib
import numpy as np

from pathlib import Path
from PIL import Image
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog


# ==========================================
# 1. PATHS
# ==========================================

BASE = Path(__file__).resolve().parent.parent

IMAGE_DIR = BASE / "ImageModel" / "outputs"
TEXT_DIR = BASE / "TextModel"

IMAGE_MODELS = {
    "Logistic Regression": IMAGE_DIR / "logistic_regression_model.joblib",
    "KNN": IMAGE_DIR / "knn_model.joblib",
    "K-Means": IMAGE_DIR / "kmeans_model.joblib"
}

TEXT_MODELS = {
    "Logistic Regression": TEXT_DIR / "logistic_regression.pkl",
    "Linear SVM": TEXT_DIR / "linear_svm.pkl"
}

CLASS_NAMES_PATH = IMAGE_DIR / "class_names.joblib"
CLUSTER_MAPPING_PATH = IMAGE_DIR / "kmeans_cluster_mapping.joblib"
PCA_PATH = IMAGE_DIR / "kmeans_pca.joblib"
SCALER_PATH = IMAGE_DIR / "feature_scaler.joblib"
FEATURE_PCA_PATH = IMAGE_DIR / "feature_pca.joblib"
VECTORIZER_PATH = TEXT_DIR / "tfidf_vectorizer.pkl"

kmeans_pca = joblib.load(PCA_PATH)
cluster_to_class = joblib.load(CLUSTER_MAPPING_PATH)

# ==========================================
# 2. PAGE SETTINGS
# ==========================================

st.set_page_config(
    page_title="ML Project",
    page_icon="🤖",
    layout="centered"
)


# ==========================================
# 3. CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #F4F6FB;
    color: #17243A;
}

.block-container {
    max-width: 900px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #17243A;
}

.subtitle {
    text-align: center;
    color: #64748B;
    font-size: 17px;
    margin-bottom: 35px;
}

.stButton button {
    height: 52px;
    border-radius: 12px;
    border: none;
    background-color: #253858;
    color: white;
    font-size: 16px;
    font-weight: 600;
    transition: 0.2s;
}

.stButton button:hover {
    background-color: #3B5278;
    color: white;
    border: none;
}

.stTextArea textarea {
    border-radius: 12px;
}

.stFileUploader {
    border-radius: 12px;
}

.result-card {
    background-color: white;
    border: 1px solid #E2E8F0;
    padding: 20px;
    border-radius: 14px;
    text-align: center;
    margin-bottom: 12px;
}

.result-title {
    color: #64748B;
    font-size: 14px;
    font-weight: 600;
}

.result-value {
    color: #17243A;
    font-size: 20px;
    font-weight: 700;
    margin-top: 10px;
    overflow-wrap: anywhere;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================

@st.cache_resource
def load_model(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found: {path}"
        )

    return joblib.load(path)


def load_class_names():
    if CLASS_NAMES_PATH.exists():
        return load_model(CLASS_NAMES_PATH)

    return None


def get_class_label(prediction, class_names):

    if class_names is None:
        return str(prediction)

    if isinstance(class_names, dict):
        return str(
            class_names.get(
                prediction,
                class_names.get(str(prediction), prediction)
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


def show_result(name, prediction):

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-title">{name}</div>
            <div class="result-value">{prediction}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def go_back():
    st.session_state.page = "Home"


# ==========================================
# 5. NAVIGATION
# ==========================================

if "page" not in st.session_state:
    st.session_state.page = "Home"


# ==========================================
# 6. HOME PAGE
# ==========================================

if st.session_state.page == "Home":

    st.markdown("# 🤖 ML Project")

    st.markdown(
        '<p class="subtitle">'
        'Explore Machine Learning Models and Predictions'
        '</p>',
        unsafe_allow_html=True
    )

    st.write("### Choose a Classification Task")

    if st.button(
        "🖼️  Image Classification",
        use_container_width=True
    ):
        st.session_state.page = "Image"
        st.rerun()

    if st.button(
        "📝  Text Classification",
        use_container_width=True
    ):
        st.session_state.page = "Text"
        st.rerun()

    if st.button(
        "📊  Numerical Prediction",
        use_container_width=True
    ):
        st.session_state.page = "Numerical"
        st.rerun()


# ==========================================
# 7. IMAGE CLASSIFICATION
# ==========================================

elif st.session_state.page == "Image":

    st.title("🖼️ Image Classification")

    if st.button("← Back to Home"):
        go_back()
        st.rerun()

    st.write(
        "Upload an image to get predictions "
        "from the trained image models."
    )

    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded:

        image = Image.open(uploaded).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            width=300
        )

        if st.button(
            "Predict",
            use_container_width=True
        ):

            try:

                # Load trained models
                models = {
                    name: load_model(path)
                    for name, path in IMAGE_MODELS.items()
                }

                # Load preprocessing
                scaler = load_model(SCALER_PATH)
                feature_pca = load_model(FEATURE_PCA_PATH)
                kmeans_pca = load_model(PCA_PATH)
                cluster_to_class = load_model(CLUSTER_MAPPING_PATH)

                class_names = load_class_names()

                # Extract image features
                raw_features = image_features(image)
                model_features = feature_pca.transform(
                    scaler.transform(raw_features)
                )

                # Logistic Regression
                pred1 = models["Logistic Regression"].predict(model_features)[0]
                pred1 = get_class_label(pred1, class_names)

                # KNN
                pred2 = models["KNN"].predict(model_features)[0]
                pred2 = get_class_label(pred2, class_names)

                # K-Means: image -> small PCA -> cluster -> class
                kmeans_features = kmeans_pca.transform(model_features)
                cluster = int(models["K-Means"].predict(kmeans_features)[0])

                class_index = cluster_to_class.get(
                    cluster, cluster_to_class.get(str(cluster))
                )

                if class_index is None:
                    pred3 = f"Cluster {cluster}"
                else:
                    pred3 = get_class_label(class_index, class_names)

                # Display results
                st.success("Prediction Completed!")
                st.subheader("Model Results")

                c1, c2, c3 = st.columns(3)

                with c1:
                    show_result("Logistic Regression", pred1)

                with c2:
                    show_result("KNN Classifier", pred2)

                with c3:
                    show_result("K-Means", pred3)

            except Exception as e:
                st.error(f"Prediction Error: {e}")
                
# ==========================================
# 8. TEXT CLASSIFICATION
# ==========================================

elif st.session_state.page == "Text":

    st.title("📝 Text Classification")

    if st.button("← Back to Home"):
        go_back()
        st.rerun()

    st.write(
        "Enter a text message to classify it "
        "using the trained text models."
    )

    user_text = st.text_area(
        "Enter your text",
        height=180,
        placeholder="Write your message here..."
    )

    if st.button(
        "Predict",
        use_container_width=True
    ):

        if not user_text.strip():

            st.warning("Please enter some text first.")

        else:

            try:

                # Load TF-IDF vectorizer
                vectorizer = load_model(
                    VECTORIZER_PATH
                )

                # Transform input text
                x = vectorizer.transform(
                    [user_text]
                )

                st.success("Prediction Completed!")

                st.subheader("Model Results")

                c1, c2 = st.columns(2)

                # Logistic Regression
                logistic = load_model(
                    TEXT_MODELS["Logistic Regression"]
                )

                pred1 = logistic.predict(x)[0]

                # Linear SVM
                svm = load_model(
                    TEXT_MODELS["Linear SVM"]
                )

                pred2 = svm.predict(x)[0]

                with c1:
                    show_result(
                        "Logistic Regression",
                        pred1
                    )

                with c2:
                    show_result(
                        "Linear SVM",
                        pred2
                    )

            except Exception as e:
                st.error(f"Prediction Error: {e}")


# ==========================================
# 9. NUMERICAL PAGE
# ==========================================

elif st.session_state.page == "Numerical":

    st.title("📊 Numerical Prediction")

    if st.button("← Back to Home"):
        go_back()
        st.rerun()

    st.markdown(
        """
        <div class="result-card" style="padding: 40px 20px;">

            <div style="font-size: 48px;">
                📈
            </div>

            <h3 style="color: #17243A;">
                Numerical Prediction
            </h3>

            <p style="color: #64748B;">
                This section will be available when
                the numerical machine learning models
                are trained and saved.
            </p>

            <p style="color: #64748B; font-size: 14px;">
                Coming Soon
            </p>

        </div>
        """,
        unsafe_allow_html=True
    )
