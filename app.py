import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2
import tempfile
import os
import io

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Dog Breed Detector",
    page_icon="🐶",
    layout="wide",
)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🐶 Dog Breed Detector")
st.markdown(
    "Upload a photo or take one with your camera to identify the **dog breed** using YOLOv8."
)

# Breed emoji map (add more as needed based on your dataset's class names)
BREED_EMOJI = {
    "labrador":    "🟡",
    "poodle":      "🐩",
    "bulldog":     "🐾",
    "german":      "🐕",
    "golden":      "🌟",
    "beagle":      "🐕‍🦺",
}

def breed_emoji(label: str) -> str:
    label_lower = label.lower()
    for key, emoji in BREED_EMOJI.items():
        if key in label_lower:
            return emoji
    return "🐶"

# ── Sidebar settings ──────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Settings")

model_path = st.sidebar.text_input(
    "Model path (.pt)",
    value="trained_yolov8_model.pt",
    help="Path to your trained dog breeds YOLOv8 weights. "
         "Use trained_yolov8_model.pt from runs/detect/dog_breeds/weights/trained_yolov8_model.pt",
)

confidence = st.sidebar.slider("Confidence threshold", 0.10, 0.95, 0.25, 0.05)
iou_thresh = st.sidebar.slider("IoU threshold (NMS)",  0.10, 0.95, 0.45, 0.05)
show_labels = st.sidebar.checkbox("Show labels",            value=True)
show_conf   = st.sidebar.checkbox("Show confidence scores", value=True)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading YOLOv8 model…")
def load_model(path: str) -> YOLO:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found at: {path}")
    return YOLO(path)

try:
    model = load_model(model_path)
    class_names = model.names  # {0: 'breed_name', ...}
    st.sidebar.success(f"✅ Model loaded: `{os.path.basename(model_path)}`")
    st.sidebar.markdown("**Detectable breeds:**")
    for cls_id, name in class_names.items():
        st.sidebar.markdown(f"- {breed_emoji(name)} {name.replace('_', ' ').title()}")
except FileNotFoundError as e:
    st.sidebar.error(str(e))
    st.stop()

# ── Helper: run inference ─────────────────────────────────────────────────────
def run_detection(img_bgr: np.ndarray):
    """Run YOLOv8 and return (annotated RGB image, list of detections)."""
    results = model.predict(
        source=img_bgr,
        conf=confidence,
        iou=iou_thresh,
        verbose=False,
    )[0]

    annotated     = results.plot(labels=show_labels, conf=show_conf)
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    detections = []
    if results.boxes is not None:
        for box in results.boxes:
            cls_id = int(box.cls[0])
            detections.append({
                "label":      class_names[cls_id],
                "confidence": float(box.conf[0]),
                "bbox":       [round(float(v), 1) for v in box.xyxy[0].tolist()],
            })

    return annotated_rgb, detections

# ── Detection summary helper ───────────────────────────────────────────────────
def show_detections(detections):
    if detections:
        st.subheader(f"🔍 {len(detections)} detection(s) found")
        for i, d in enumerate(detections, 1):
            emoji = breed_emoji(d["label"])
            label = d["label"].replace("_", " ").title()
            st.markdown(
                f"{emoji} **{label}** — confidence: `{d['confidence']:.2%}`  \n"
                f"&nbsp;&nbsp;&nbsp;&nbsp;BBox (x1, y1, x2, y2): `{d['bbox']}`"
            )
    else:
        st.info("No dog breeds detected. Try lowering the confidence threshold.")

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab_upload, tab_camera = st.tabs(["📁 Upload Image", "📷 Camera"])

# ── Tab 1: Upload ──────────────────────────────────────────────────────────────
with tab_upload:
    uploaded = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="upload",
    )

    if uploaded:
        pil_img = Image.open(uploaded).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original")
            st.image(pil_img, use_container_width=True)

        with st.spinner("Detecting dog breeds…"):
            annotated_rgb, detections = run_detection(img_bgr)

        with col2:
            st.subheader("Detected")
            st.image(annotated_rgb, use_container_width=True)

        st.divider()
        show_detections(detections)

        # Download button
        buf = io.BytesIO()
        Image.fromarray(annotated_rgb).save(buf, format="PNG")
        st.download_button(
            "⬇️ Download annotated image",
            data=buf.getvalue(),
            file_name="dog_breed_result.png",
            mime="image/png",
        )

# ── Tab 2: Camera ──────────────────────────────────────────────────────────────
with tab_camera:
    camera_img = st.camera_input("Take a photo of a dog")

    if camera_img:
        pil_img = Image.open(camera_img).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original")
            st.image(pil_img, use_container_width=True)

        with st.spinner("Detecting dog breeds…"):
            annotated_rgb, detections = run_detection(img_bgr)

        with col2:
            st.subheader("Detected")
            st.image(annotated_rgb, use_container_width=True)

        st.divider()
        show_detections(detections)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Built with [Streamlit](https://streamlit.io) · "
    "Powered by [Ultralytics YOLOv8](https://ultralytics.com) · "
    "Dataset from [Roboflow](https://universe.roboflow.com/kenneth-evangelista/6-dog-breeds-kjjhj)"
)
