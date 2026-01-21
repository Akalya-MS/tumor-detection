import streamlit as st
import torch
import torchvision.transforms as transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from PIL import Image
import numpy as np
import tensorflow as tf
import cv2

# ----------------------------------------------------
# 1. LOAD MODELS
# ----------------------------------------------------

@st.cache_resource
def load_brain_frcnn():
    """Load Faster R-CNN Brain Tumor Detector"""
    try:
        checkpoint = torch.load(
            r"E:\lung_tumor\models_final\faster_rcnn_brain_tumor.pth",
            map_location="cpu"
        )

        # If only state_dict is saved
        if isinstance(checkpoint, dict):
            model = fasterrcnn_resnet50_fpn(weights=None)
            in_features = model.roi_heads.box_predictor.cls_score.in_features
            model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes=2)
            model.load_state_dict(checkpoint)
        else:
            model = checkpoint

        model.eval()
        return model
    except Exception as e:
        st.error(f"Error loading Faster R-CNN model: {str(e)}")
        return None

@st.cache_resource
def load_lung_unet():
    """Load Lung Tumor U-Net (Keras model)"""
    try:
        model = tf.keras.models.load_model(
            r"E:\lung_tumor\models_final\unet_keras_best_weights.h5",
            compile=False
        )
        return model
    except Exception as e:
        st.error(f"Error loading U-Net model: {str(e)}")
        return None

# ----------------------------------------------------
# 2. PREPROCESSING FUNCTIONS
# ----------------------------------------------------

def preprocess_unet_img_cv(img):
    """Convert PIL → CV2 and resize for U-Net"""
    img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    img_resized = cv2.resize(img_cv, (256, 256))
    input_img = np.expand_dims(img_resized / 255.0, axis=0)
    return img_cv, input_img

# ----------------------------------------------------
# 3. PREDICTION FUNCTIONS
# ----------------------------------------------------

def predict_brain_frcnn(img):
    """Run brain tumor detection with Faster R-CNN"""
    model = load_brain_frcnn()
    if model is None:
        return None

    tensor = transforms.ToTensor()(img)
    with torch.no_grad():
        prediction = model([tensor])
    return prediction

def predict_lung_unet_bounding_box(img):
    """Run lung tumor segmentation with U-Net"""
    model = load_lung_unet()
    if model is None:
        return None, None, None

    img_cv, input_img = preprocess_unet_img_cv(img)
    orig_h, orig_w = img_cv.shape[:2]

    mask_pred = model.predict(input_img, verbose=0)[0]
    mask_pred = (mask_pred > 0.5).astype(np.uint8)
    mask_pred = cv2.resize(mask_pred, (orig_w, orig_h))

    coords = np.column_stack(np.where(mask_pred > 0))
    if len(coords) == 0:
        return None, None, mask_pred

    x, y, w, h = cv2.boundingRect(coords)
    x1, y1, x2, y2 = x, y, x + w, y + h

    out_img = img_cv.copy()
    cv2.rectangle(out_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(out_img, "Tumor", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    out_img_rgb = cv2.cvtColor(out_img, cv2.COLOR_BGR2RGB)
    return out_img_rgb, mask_pred, out_img_rgb

# ----------------------------------------------------
# 4. STREAMLIT UI
# ----------------------------------------------------

st.title("🧠🫁 Medical Tumor Detection System")
st.write("Upload an image and select the organ for tumor detection.")

col1, col2 = st.columns(2)
with col1:
    organ_type = st.selectbox("🔍 Select Organ", ["Brain", "Lung"])
with col2:
    scan_type = st.selectbox("📊 Select Scan Type", ["MRI Scan", "CT Scan"])

st.write("---")

uploaded_file = st.file_uploader(f"📤 Upload {scan_type} of {organ_type}", type=["jpg", "jpeg", "png"])

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption=f"Uploaded {scan_type} - {organ_type}", width=400)

    if st.button("🔬 Run Analysis"):
        with st.spinner(f"Analyzing {organ_type} scan..."):

            if organ_type == "Brain":
                st.subheader("🧠 Brain Tumor Detection")
                prediction = predict_brain_frcnn(img)
                if prediction is not None:
                    boxes = prediction[0]['boxes'].cpu().numpy()
                    scores = prediction[0]['scores'].cpu().numpy()
                    high_conf = scores > 0.5

                    if np.any(high_conf):
                        img_np = np.array(img)
                        for box, score in zip(boxes, scores):
                            if score > 0.5:
                                x1, y1, x2, y2 = box.astype(int)
                                cv2.rectangle(img_np, (x1, y1), (x2, y2), (0, 255, 0), 3)
                                cv2.putText(img_np, f"Tumor: {score*100:.1f}%", (x1, y1-10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        st.image(img_np, caption="Tumor Location Highlighted", use_container_width=True)
                    else:
                        st.info("No tumors detected with confidence > 0.5")
                else:
                    st.error("Detection failed. Check error messages above.")

            elif organ_type == "Lung":
                st.subheader("🫁 Lung Tumor Analysis")
                final_out, mask, _ = predict_lung_unet_bounding_box(img)
                if final_out is None and mask is None:
                    st.error("Segmentation failed.")
                elif final_out is None:
                    st.success("No tumor detected in lung scan")
                    if mask is not None:
                        st.image(mask * 255, caption="Segmentation Mask (No tumor found)", use_container_width=True)
                else:
                    st.error("⚠️ Lung Tumor Detected!")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.image(mask * 255, caption="Tumor Segmentation Mask", use_container_width=True)
                    with col2:
                        st.image(final_out, caption="Tumor Location with Bounding Box", use_container_width=True)

st.write("---")
st.caption("🏥 AI-Powered Tumor Detection System | Brain & Lung")

