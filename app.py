import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

from preprocess import preprocess

# Load ANN model
model = load_model("digit_model.h5")

st.title("Handwritten Digit Recognition using ANN + OpenCV")

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        width=250
    )

    processed = preprocess(image)

    if processed is not None:

        prediction = model.predict(
            processed,
            verbose=0
        )

        digit = np.argmax(prediction)

        confidence = np.max(prediction) * 100

        st.success(
            f"Predicted Digit : {digit}"
        )

        st.write(
            f"Confidence : {confidence:.2f}%"
        )

        st.subheader("Prediction Probabilities")

        st.bar_chart(prediction[0])

    else:

        st.error(
            "No handwritten digit detected."
        )