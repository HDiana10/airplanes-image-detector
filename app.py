import io
import os
import cv2
import json
import time
import base64
import requests
import numpy as np
from PIL import Image
import streamlit as st

# ML: YOLOv8 (ultralytics)
from ultralytics import YOLO

############################
# Helpers
############################

COCO_AIRPLANE_NAME = "airplane"

@st.cache_resource(show_spinner=False)
def load_model(model_name: str = "yolov8n.pt"):
    # "n" = nano (rapid), alternativ: "yolov8s.pt" (mai bun, puțin mai lent)
    return YOLO(model_name)

def read_image_from_upload(uploaded_file) -> Image.Image:
    return Image.open(uploaded_file).convert("RGB")

def read_image_from_url(url: str) -> Image.Image:
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return Image.open(io.BytesIO(resp.content)).convert("RGB")

def pil_to_cv(img_pil: Image.Image) -> np.ndarray:
    # PIL RGB -> OpenCV BGR
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def draw_boxes(image_bgr: np.ndarray, boxes, labels, scores, color=(0, 200, 0)) -> np.ndarray:
    img = image_bgr.copy()
    for (x1, y1, x2, y2), lbl, sc in zip(boxes, labels, scores):
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        text = f"{lbl} {sc:.2f}"
        cv2.putText(img, text, (int(x1), int(y1)-6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return img

############################
# Copernicus Sentinel-2 WMS preview (demo connector)
############################
# ATENȚIE: e doar PREVIEW (WMS). Bun pentru a demonstra "conectarea la baza de date".
# Pentru detecția de avioane ai nevoie de imagini VHR (upload/URL).

def sentinel2_wms_get_image(bbox: tuple, width: int = 1024, height: int = 1024, time_str: str = "2024-07-01"):
    """
    Fetch a Sentinel-2 RGB preview via public WMS (Copernicus Browser).
    bbox = (minx, miny, maxx, maxy) in EPSG:4326
    """
    wms_url = "https://services.sentinel-hub.com/ogc/wms/1b36b3e2-2f4a-4f1b-8c6a-xxxxxxxxxxxx"  # <-- PENTRU PROD: înlocuiește cu propriul WMS (Sentinel Hub) sau folosește un endpoint public.
    # Dacă nu ai cheie/cont, poți demonstra cu un tile static (mai simplu pentru pitch).
    # Alternativ: arată doar UI și folosește Upload/URL pentru detecție.

    # Ca fallback (fără cheie), returnăm None.
    return None

############################
# Streamlit UI
############################

st.set_page_config(page_title="Runway & Air-Asset Monitor (Demo)", layout="wide")
st.title("✈️ Runway & Air-Asset Activity Monitoring — Demo")

st.markdown(
    """
**Goal:** detect & count airplanes in high-resolution imagery.  
**Data sources:**  
- 🔵 *Upload/URL* (recommended for airplane detection – needs VHR)  
- 🟢 *Sentinel-2 WMS preview* (shows runway area, not suitable for counting airplanes)
"""
)

# Sidebar – data source
st.sidebar.header("Data source")
data_mode = st.sidebar.radio(
    "Choose input",
    ["Upload image", "Image URL", "Sentinel-2 WMS (preview)"],
    index=0
)

uploaded_img = None
img_pil = None

if data_mode == "Upload image":
    f = st.sidebar.file_uploader("Upload a VHR image (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if f:
        img_pil = read_image_from_upload(f)

elif data_mode == "Image URL":
    url = st.sidebar.text_input("Paste image URL (VHR recommended)")
    if url:
        try:
            img_pil = read_image_from_url(url)
        except Exception as e:
            st.sidebar.error(f"Failed to fetch image: {e}")

else:
    st.sidebar.markdown("**Note:** WMS preview is for runway visuals, not airplanes.")
    st.sidebar.markdown("Provide a bbox (EPSG:4326):")
    minx = st.sidebar.number_input("minx (lon)", value=26.05)
    miny = st.sidebar.number_input("miny (lat)", value=44.54)
    maxx = st.sidebar.number_input("maxx (lon)", value=26.13)
    maxy = st.sidebar.number_input("maxy (lat)", value=44.60)
    date = st.sidebar.text_input("Date (YYYY-MM-DD)", value="2024-07-01")
    if st.sidebar.button("Fetch Sentinel-2 preview"):
        with st.spinner("Fetching WMS preview..."):
            img = sentinel2_wms_get_image((minx, miny, maxx, maxy), 1024, 1024, date)
            if img is None:
                st.warning("WMS endpoint not configured for this demo. Use Upload/URL for airplane counting.")
            else:
                img_pil = img

# Model select
st.sidebar.header("Model settings")
model_name = st.sidebar.selectbox("YOLO model", ["yolov8n.pt", "yolov8s.pt"], index=0)
conf_thres = st.sidebar.slider("Confidence threshold", 0.1, 0.8, 0.35, 0.05)

# Run button
run = st.sidebar.button("Run detection")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Input image")
    if img_pil is not None:
        st.image(img_pil, use_column_width=True, caption="Input")
    else:
        st.info("Load an image (Upload/URL) to begin.")

with col2:
    st.subheader("Detections")

    if run:
        if img_pil is None:
            st.warning("No image loaded.")
        else:
            with st.spinner("Loading model & running inference..."):
                model = load_model(model_name)
                # Ultralytics expects np array (RGB) or path; we pass numpy
                img_np = np.array(img_pil)  # RGB
                results = model.predict(img_np, conf=conf_thres, verbose=False)

                # Parse results
                total_airplanes = 0
                vis_img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                for r in results:
                    boxes = r.boxes
                    if boxes is None:
                        continue
                    # class names:
                    names = r.names  # dict: id -> name
                    # build filtered lists
                    drawn_boxes = []
                    drawn_labels = []
                    drawn_scores = []
                    for b in boxes:
                        cls_id = int(b.cls.cpu().numpy().item())
                        cls_name = names.get(cls_id, str(cls_id))
                        conf = float(b.conf.cpu().numpy().item())
                        xyxy = b.xyxy.cpu().numpy().reshape(-1).tolist()  # [x1,y1,x2,y2]
                        if cls_name == COCO_AIRPLANE_NAME:
                            total_airplanes += 1
                            drawn_boxes.append(xyxy)
                            drawn_labels.append(cls_name)
                            drawn_scores.append(conf)
                    vis_img_bgr = draw_boxes(vis_img_bgr, drawn_boxes, drawn_labels, drawn_scores, color=(0, 200, 0))

                st.metric("✈️ Airplanes detected", value=int(total_airplanes))
                st.image(cv2.cvtColor(vis_img_bgr, cv2.COLOR_BGR2RGB), use_column_width=True, caption="Detections")
                st.caption(f"Model: {model_name} | conf ≥ {conf_thres}")