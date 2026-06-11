import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import os
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
import datetime

# =========================
# PDF FUNCTION
# =========================
def generate_pdf(patient_name, prediction, confidence):
    file_name = "Brain_Tumor_Report.pdf"
    c = canvas.Canvas(file_name, pagesize=A4)
    width, height = A4

    # Header
    c.setFont("Helvetica-Bold", 18)
    c.drawCentredString(width / 2, height - 50, "CITY CARE HOSPITAL")

    c.setFont("Helvetica", 12)
    c.drawCentredString(width / 2, height - 80, "Brain MRI Diagnostic Report")

    c.line(50, height - 100, width - 50, height - 100)

    # Patient info
    c.drawString(60, height - 140, f"Patient Name: {patient_name}")
    c.drawString(60, height - 165, f"Date: {datetime.datetime.now().strftime('%d-%m-%Y %H:%M')}")

    c.line(50, height - 190, width - 50, height - 190)

    # Diagnosis
    c.setFont("Helvetica-Bold", 13)
    c.drawString(60, height - 230, "Diagnosis Result:")

    c.setFont("Helvetica", 12)
    c.drawString(80, height - 260, f"Tumor Type: {prediction.upper()}")
    c.drawString(80, height - 285, f"Confidence: {confidence:.2f}%")

    # Doctor remark
    c.setFont("Helvetica-Bold", 13)
    c.drawString(60, height - 320, "Doctor Remark:")

    c.setFont("Helvetica", 11)
    if prediction == "notumor":
        remark = "No tumor detected. MRI appears normal."
    else:
        remark = "Tumor detected. Further medical evaluation is recommended."

    c.drawString(80, height - 350, remark)

    # Footer
    c.setFont("Helvetica", 10)
    c.drawString(60, height - 420, "Disclaimer: AI-generated report. Consult a doctor.")

    c.drawString(60, height - 470, "Doctor Signature:")
    c.drawString(60, height - 490, "________________________")

    c.save()
    return file_name


# =========================
# CHECK MODEL FILES
# =========================
if not os.path.exists("models/brain_model.h5"):
    st.error("❌ brain_model.h5 not found in models/")
    st.stop()

if not os.path.exists("models/brain_tumor_model.h5"):
    st.error("❌ brain_tumor_model.h5 not found in models/")
    st.stop()

# =========================
# LOAD MODELS
# =========================
brain_model = tf.keras.models.load_model("models/brain_model.h5")
tumor_model = tf.keras.models.load_model("models/brain_tumor_model.h5")

tumor_classes = ['glioma', 'meningioma', 'notumor', 'pituitary']
IMG_SIZE = 224

# =========================
# UI
# =========================
st.set_page_config(page_title="Brain Tumor Detection", page_icon="🧠")

st.title("🧠 Brain Tumor Detection System")
st.write("Upload MRI image to detect tumor and generate doctor report")

# Patient input
patient_name = st.text_input("👤 Enter Patient Name")

# Upload
uploaded_file = st.file_uploader("📤 Upload MRI Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:

    # Fix RGBA → RGB
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("🔍 Analyze Image"):

        # Preprocess
        img = np.array(image)

        if len(img.shape) == 3 and img.shape[2] == 4:
            img = img[:, :, :3]

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0
        img = np.expand_dims(img, axis=0)

        st.write("⏳ Processing...")

        # =========================
        # STEP 1: BRAIN CHECK
        # =========================
        brain_pred = brain_model.predict(img)[0][0]

        if brain_pred > 0.5:
            st.error("❌ This is NOT a Brain MRI Image")
            st.write(f"Confidence: {round(brain_pred * 100, 2)}%")

        else:
            st.success("✅ Brain MRI Image Detected")

            # =========================
            # STEP 2: TUMOR CLASSIFICATION
            # =========================
            tumor_pred = tumor_model.predict(img)[0]

            predicted_index = np.argmax(tumor_pred)
            predicted_class = tumor_classes[predicted_index]
            confidence = tumor_pred[predicted_index]

            # Output
            st.subheader("📄 Diagnosis Report")
            st.write(f"**Tumor Type:** {predicted_class.upper()}")
            st.write(f"**Confidence:** {round(confidence * 100, 2)}%")

            if predicted_class == "notumor":
                st.success("✅ No tumor detected")
            else:
                st.warning("⚠️ Tumor detected. Consult doctor")

            # =========================
            # PDF DOWNLOAD
            # =========================
            if patient_name.strip() == "":
                st.warning("⚠️ Please enter patient name to download report")
            else:
                pdf_file = generate_pdf(patient_name, predicted_class, confidence)

                with open(pdf_file, "rb") as f:
                    st.download_button(
                        label="📥 Download Doctor Report",
                        data=f,
                        file_name="Brain_Tumor_Report.pdf",
                        mime="application/pdf"
                    )

# Footer
st.markdown("---")
st.caption("CNN-Based Brain Tumor Detection System ")