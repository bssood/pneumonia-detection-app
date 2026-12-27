
import streamlit as st
import numpy as np
import pydicom
import cv2
import io
import json
from pathlib import Path
import keras

from keras.applications.vgg16 import preprocess_input as vgg_preprocess
from keras.applications.mobilenet_v2 import preprocess_input as mobile_preprocess

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "best_pneumonia_model.keras"
METADATA_PATH = BASE_DIR / "model_metadata.json"

st.set_page_config(
    page_title="Pneumonia Detection",
    page_icon="🩺"
)

st.title("Pneumonia Detection using Deep Learning")

st.write(
    "Upload a chest X-ray DICOM image to predict its diagnostic class."
)

st.warning(
    "Educational demonstration only. "
    "This model is not validated for clinical diagnosis."
)

with open(METADATA_PATH, "r") as f:
    metadata = json.load(f)

CLASS_NAMES = metadata["class_names"]
BACKBONE = metadata["backbone"]
IMG_SIZE = metadata["image_size"]


@st.cache_resource
def load_model():
    return keras.models.load_model(MODEL_PATH)


model = load_model()


def preprocess_image(uploaded_file):

    dicom = pydicom.dcmread(
        io.BytesIO(uploaded_file.getvalue())
    )

    image = dicom.pixel_array

    if image.ndim == 3 and image.shape[-1] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    if image.ndim != 2:
        raise ValueError("Expected a single grayscale X-ray image")

    image = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE)
    )

    image = image.astype(np.float32)

    image_min = image.min()
    image_max = image.max()

    image = (
        image - image_min
    ) / (
        image_max - image_min + 1e-8
    )

    display_image = image.copy()

    # Convert grayscale to three channels
    image = np.stack([image] * 3, axis=-1)

    image = image * 255.0

    if BACKBONE == "VGG16":
        image = vgg_preprocess(image)

    elif BACKBONE == "MobileNetV2":
        image = mobile_preprocess(image)

    else:
        raise ValueError("Unsupported backbone")

    image = np.expand_dims(image, axis=0)

    return image, display_image


uploaded_file = st.file_uploader(
    "Upload a DICOM image",
    type=["dcm"]
)

if uploaded_file is not None:

    try:
        processed_image, display_image = preprocess_image(
            uploaded_file
        )

        st.image(
            display_image,
            caption="Uploaded Chest X-ray",
            clamp=True
        )

        if st.button("Predict"):

            probabilities = model.predict(
                processed_image,
                verbose=0
            )[0]

            predicted_index = int(np.argmax(probabilities))

            st.success(
                f"Predicted Class: {CLASS_NAMES[predicted_index]}"
            )

            st.subheader("Prediction Probabilities")

            for class_name, probability in zip(
                CLASS_NAMES,
                probabilities
            ):
                st.write(
                    f"{class_name}: {probability * 100:.2f}%"
                )

    except Exception as e:
        st.error(f"Unable to process image: {e}")
