import tensorflow as tf
import numpy as np
import cv2

# =========================
# LOAD MODELS
# =========================
brain_model = tf.keras.models.load_model("models/brain_model.h5")       # Model 1
tumor_model = tf.keras.models.load_model("models/brain_tumor_model.h5") # Model 2

# Class names for tumor model
tumor_classes = ['glioma', 'meningioma', 'notumor', 'pituitary']

IMG_SIZE = 224
IMAGE_PATH = "Capture5.PNG"   # 👈 Change image name here

# =========================
# LOAD IMAGE
# =========================
img = cv2.imread(IMAGE_PATH)

if img is None:
    print("❌ Error: Image not found.")
    exit()

# Preprocess
img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img_normalized = img_resized / 255.0
img_input = np.expand_dims(img_normalized, axis=0)

print("\n==============================")

# =========================
# STEP 1: BRAIN CHECK
# =========================
brain_pred = brain_model.predict(img_input)[0][0]

# If output closer to 1 → NOT BRAIN
# If output closer to 0 → BRAIN

if brain_pred > 0.5:
    print("❌ This is NOT a Brain MRI Image")
    print("📊 Brain Model Confidence:", round(brain_pred * 100, 2), "%")
    print("==============================\n")
    exit()

print("✅ Valid Brain MRI Image Detected")

# =========================
# STEP 2: TUMOR CLASSIFICATION
# =========================
tumor_pred = tumor_model.predict(img_input)[0]

predicted_index = np.argmax(tumor_pred)
predicted_class = tumor_classes[predicted_index]
confidence = tumor_pred[predicted_index]

# =========================
# FINAL RESULT
# =========================
print("\n🧠 Predicted Tumor Type :", predicted_class.upper())
print("📊 Confidence           :", round(confidence * 100, 2), "%")

if predicted_class == "notumor":
    print("✅ Result: No tumor detected.")
else:
    print("⚠️ Result: Tumor detected. Consult doctor.")

print("==============================\n")