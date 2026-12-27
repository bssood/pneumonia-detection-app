# Pneumonia Detection using Deep Learning

This project classifies chest X-ray DICOM images into three classes:

1. Normal
2. Lung Opacity
3. No Lung Opacity / Not Normal

## Technologies

- Python
- TensorFlow / Keras
- Streamlit
- Docker
- GitHub Codespaces

## Run using Docker

Build:

    docker build -t pneumonia-detection .

Run:

    docker run --rm -p 8501:8501 pneumonia-detection

Open port 8501 in your browser.

## Model

The application uses a pretrained CNN with a three-class
softmax classification head.

## Disclaimer

This is an educational demonstration and is not intended
for clinical diagnosis.
