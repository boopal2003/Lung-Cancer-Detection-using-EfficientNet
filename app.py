import os

import gdown
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Lung Cancer Detection", layout="centered")

MODEL_PATH = "EffNet_lung_cancer.h5"
FILE_ID = "10MSXkQzSOShPfPllGcMxT90aSTc9db54"  # trained model on Google Drive
IMG_SIZE = 224  # same input size as training

# Same order as training (class folders sorted alphabetically: lung_aca, lung_bnt, lung_scc)
CLASS_LABELS = ["Lung Adenocarcinoma", "Benign Lung Tissue", "Lung Squamous Cell Carcinoma"]


@st.cache_resource
def get_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading model (first run only)..."):
            gdown.download(id=FILE_ID, output=MODEL_PATH, quiet=True)
    return load_model(MODEL_PATH)


st.title("🫁 AI-Assisted Lung Cancer Detection")
st.markdown("Upload a **lung histopathology image** (H&E-stained tissue slide) to classify it.")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded image", use_container_width=True)

    x = np.asarray(img.resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255.0
    probs = get_model().predict(np.expand_dims(x, axis=0))[0]

    st.markdown(f"### Prediction: **{CLASS_LABELS[int(np.argmax(probs))]}**")
    st.caption("Confidence per class")
    for label, p in zip(CLASS_LABELS, probs):
        st.progress(float(p), text=f"{label}: {p:.1%}")

    st.caption("For research and education only. Not a medical diagnosis.")
