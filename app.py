import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

# Load model
model = tf.keras.models.load_model("mnist_model.h5")

# App UI
st.title("🧠 MNIST Digit Recognizer")
st.write("Upload a 28x28 grayscale image of a digit (0–9)")

uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('L')  # Convert to grayscale

    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Resize to 28x28 if needed
    if image.size != (28, 28):
        image = ImageOps.fit(image, (28, 28), Image.ANTIALIAS)

    # Preprocess the image
    img_array = np.array(image)
    img_array = img_array.reshape(1, 28, 28, 1)
    img_array = img_array.astype("float32") / 255.0

    # Make prediction
    prediction = model.predict(img_array)
    predicted_digit = np.argmax(prediction)

    st.markdown(f"### 🎯 Predicted Digit: `{predicted_digit}`")

    st.bar_chart(prediction[0])
