import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# --- Config ---
IMG_SIZE = 128
TEST_DIR = "test_images"  # Folder with test images
CLASSES = ['Plastic', 'Organic', 'Metal']  # Update if your labels differ

# --- Load Model ---
model = load_model("garbage_model.h5")
print("✅ Model loaded")

# --- Helper: Predict Single Image ---
def predict_image(img_path):
    img = Image.open(img_path).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)[0]
    class_idx = np.argmax(predictions)
    confidence = float(predictions[class_idx])

    return CLASSES[class_idx], confidence

# --- Run on All Images in Folder ---
for filename in os.listdir(TEST_DIR):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        file_path = os.path.join(TEST_DIR, filename)
        label, conf = predict_image(file_path)
        print(f"{filename} --> 🏷️ {label} ({conf:.2%} confidence)")
