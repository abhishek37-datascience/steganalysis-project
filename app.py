# /teamspace/studios/this_studio/steganalysis_project/src/app.py
# Streamlit UI: Steganographic Image Detection (Features V3 -> Scaler+PCA+SVM pipeline)

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Tuple, Dict, Any, List

import numpy as np
import streamlit as st
import joblib
from PIL import Image

# -----------------------------
# Paths
# -----------------------------
APP_PATH = Path(__file__).resolve()
PROJECT_ROOT = APP_PATH.parents[1]  # .../steganalysis_project
MODELS_DIR = PROJECT_ROOT / "models"
PIPELINE_PATH = MODELS_DIR / "pipeline_tuned.pkl"

# Make project importable: import src.features
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.features as ft  


# -----------------------------
# Streamlit config
# -----------------------------
st.set_page_config(
    page_title="Steganalysis (PCA + SVM)",
    layout="wide"
)

st.title("Automated Detection of Steganographic Images")
st.caption("Pipeline: Feature Extraction (V3) → StandardScaler → PCA → SVM (RBF)")

with st.expander("🔬 How does this work? (Model Explanation)"):
    st.markdown(
        """
        This application uses a Machine Learning model to detect whether an image contains **steganography** (hidden data).
        Here's a simplified breakdown of the process:

        1.  **Feature Extraction (V3)**: When you upload an image, the first step is to extract specific characteristics, or "features," from it. These features are numerical representations that capture subtle patterns in the image that might indicate the presence of hidden data. Our 'V3' feature set is designed to be highly effective for this task.
        2.  **StandardScaler**: The extracted features are then standardized. This means they are adjusted to have a common scale, which helps the subsequent machine learning steps perform better.
        3.  **Principal Component Analysis (PCA)**: Images have a very large number of features, many of which might be redundant or less important. PCA is used to reduce the dimensionality of the feature set, focusing on the most important underlying patterns. This makes the model more efficient and robust.
        4.  **Support Vector Machine (SVM) (RBF)**: Finally, a Support Vector Machine (SVM) model, using a Radial Basis Function (RBF) kernel, is used for classification. The SVM is trained to distinguish between "Cover" images (no hidden data) and "Stego" images (containing hidden data) based on the processed features. It learns a decision boundary to make this classification.

        Essentially, the model looks for statistical anomalies introduced by embedding hidden data, even if those changes are imperceptible to the human eye.
        """
    )


# -----------------------------
# Cache model
# -----------------------------
@st.cache_resource
def load_pipeline():
    if not PIPELINE_PATH.exists():
        raise FileNotFoundError(
            f"Model pipeline not found at: {PIPELINE_PATH}\n"
            "Train the model first (02_train_svm.ipynb) to generate pipeline_tuned.pkl."
        )
    return joblib.load(PIPELINE_PATH)


def extract_features_from_file(img_path: Path) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
    feats, names, meta = ft.extract_features_from_path(img_path)
    x = np.asarray(feats, dtype=np.float32).reshape(1, -1)
    return x, names, meta


def safe_open_image(uploaded) -> Image.Image:
    # Open with PIL safely
    im = Image.open(uploaded)
    im.load()
    return im


# -----------------------------
# Sidebar controls
# -----------------------------
with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Decision threshold (P(stego) ≥ threshold)", 0.05, 0.95, 0.50, 0.01)
    show_meta = st.checkbox("Show preprocessing/meta details", value=True)
    show_probs = st.checkbox("Show probability details", value=True)
    show_features = st.checkbox("Show feature vector summary", value=False)
    st.divider()
    st.write("Model file:")
    st.code(str(PIPELINE_PATH), language="text")


# -----------------------------
# Main UI
# -----------------------------
pipeline = load_pipeline()

uploaded = st.file_uploader(
    "Upload an image (PNG/JPG/JPEG)",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=False
)

if uploaded is not None:
    # Preview
    try:
        im_preview = safe_open_image(uploaded)
        col1, col2 = st.columns([1, 1])
        with col1:
            st.subheader("Input preview")
            st.image(im_preview, use_container_width=True)
            st.write(f"Mode: {im_preview.mode}  |  Size: {im_preview.size}")
    except Exception as e:
        st.error(f"Could not open image. Error: {e}")
        st.stop() # Ensure execution stops if image cannot be opened


    # Save upload to temp file so our extractor can read by path
    # This part is now safely guarded by the previous checks
    suffix = Path(uploaded.name).suffix.lower()
    if suffix not in [".png", ".jpg", ".jpeg"]:
        suffix = ".png"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getbuffer())
        tmp_path = Path(tmp.name)

    # Feature extraction + prediction
    try:
        x, feat_names, meta = extract_features_from_file(tmp_path)

        # Predict
        proba_stego = float(pipeline.predict_proba(x)[0, 1])
        pred_default = int(pipeline.predict(x)[0])  # model default decision (threshold=0.5 internally)
        pred_thresh = 1 if proba_stego >= float(threshold) else 0

        label_map = {0: "Cover", 1: "Stego"}
        label_default = label_map[pred_default]
        label_thresh = label_map[pred_thresh]

        # Confidence as "probability of predicted class"
        conf_default = proba_stego if pred_default == 1 else (1.0 - proba_stego)
        conf_thresh = proba_stego if pred_thresh == 1 else (1.0 - proba_stego)

        with col2:
            st.subheader("Analysis Results")

            # Overall prediction summary
            if label_thresh == "Stego":
                st.markdown(f"**Outcome**: This image is likely a :red[**Stego image**] (Hidden data detected!)")
                st.markdown(f"*(Based on a {proba_stego:.2%} probability of steganography, with your threshold set at {threshold:.2%})*")
            else:
                st.markdown(f"**Outcome**: This image is likely a :green[**Cover image**] (No hidden data detected!)")
                st.markdown(f"*(Based on a {proba_stego:.2%} probability of steganography, with your threshold set at {threshold:.2%})*")

            # Probability and Confidence details (optional)
            if show_probs:
                with st.expander("Show detailed probabilities and confidence"):
                    st.write(f"- **Probability of Stego (P(Stego))**: {proba_stego:.4f}")
                    st.info("This is the model's calculated likelihood that the image contains hidden data. A higher number indicates a stronger belief in steganography.")
                    
                    st.write(f"- **Confidence in this classification**: {conf_thresh:.4f}")
                    st.info("This represents how certain the model is about its final 'Stego' or 'Cover' classification based on your threshold.")
                    
                    if pred_default != pred_thresh:
                        st.write(f"- **Model's Default Prediction**: {label_default}")
                        st.info("This is what the model would predict using its internal 0.5 probability threshold, before applying your custom threshold.")

            # Progress bar for visual probability
            st.progress(min(max(proba_stego, 0.0), 1.0))

        # Optional details
        if show_meta:
            with st.expander("Show Extractor Meta Details"):
                st.json(meta)

        if show_features:
            with st.expander("Show Feature Vector Summary"):
                st.write(f"**Feature Dimension**: {x.shape[1]}")
                st.write("These are the numerical characteristics extracted from the image and used by the model. Showing a summary of the first 25 features:")
                st.write("**Feature Values (first 25):**")
                st.code(str(x.flatten()[:25]), language="python")
                st.write("**Feature Names (first 25):**")
                st.code(str(feat_names[:25]), language="python")

    except Exception as e:
        st.error(f"Prediction failed: {e}")
    finally:
        # Best-effort cleanup of temp file
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
else:
    st.info("Upload an image to detect whether it is Cover or Stego.")
    st.stop()

st.divider()
st.caption(
    "Note: This detector is trained for LSB stego generated at a fixed payload rate. "
    "Real-world stego may differ."
)
