import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
import pyrebase
import datetime
from firebase_config import firebaseConfig

# Firebase Setup
firebase = pyrebase.initialize_app(firebaseConfig)
db = firebase.database()

# Load model
model = tf.keras.models.load_model("garbage_model.h5")
classes = ['Plastic', 'Organic', 'Metal']
IMG_SIZE = 128

# Streamlit UI
st.title("🗑️ Garbage Classifier")
st.markdown("Upload an image of garbage to classify as **Plastic**, **Organic**, or **Metal**")

uploaded_file = st.file_uploader("📤 Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="📸 Uploaded Image", use_column_width=True)

    # Preprocessing
    img = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    if st.button("🧠 Classify"):
        prediction = model.predict(img_array)[0]
        label_index = np.argmax(prediction)
        confidence = float(prediction[label_index])  # Convert to float for JSON serialization
        label = classes[label_index]

        st.markdown(f"### 🧾 **Prediction**: `{label}`")
        st.markdown(f"**Confidence**: `{confidence:.2%}`")

        # 🔄 Log to Firebase (without image due to storage limits)
        log_data = {
            "filename": uploaded_file.name,
            "predicted_class": label,
            "confidence": confidence,
            "timestamp": datetime.datetime.now().isoformat()
        }
        db.child("classification_logs").push(log_data)
        st.success("✅ Prediction logged to Firebase!")
