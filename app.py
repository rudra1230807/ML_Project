import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from collections import Counter
import pandas as pd
import time

# ---------------- CONFIG ----------------
CONF_THRESHOLD = 0.6
FRAME_SKIP = 2

# ✅ Only these will be stacked
STACK_CLASSES = ["ic", "capacitor", "ultrasonic"]

EXPECTED = {
    "ic": 2,
    "capacitor": 2,
    "ultrasonic": 1
}

# ---------------- SESSION STATE ----------------
if "total_counts" not in st.session_state:
    st.session_state.total_counts = Counter()

if "last_detected" not in st.session_state:
    st.session_state.last_detected = Counter()

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

st.set_page_config(layout="wide")
st.title("🤖 Smart AI Inventory Dashboard (Selective Stack Mode)")

mode = st.radio("Select Mode", ["📷 Camera", "🖼 Upload"])

# ---------------- DETECTION ----------------
def detect(frame):
    results = model.predict(frame, conf=CONF_THRESHOLD, verbose=False)

    labels = []
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            labels.append(model.names[cls_id])

    counts = Counter(labels)
    annotated = results[0].plot()

    return counts, annotated

# ---------------- STACK MODE (SELECTIVE) ----------------
def update_stack_camera(counts):
    new_counts = Counter()

    for item in STACK_CLASSES:
        curr = counts.get(item, 0)
        prev = st.session_state.last_detected.get(item, 0)

        if curr > prev:
            new_counts[item] = curr - prev

    st.session_state.total_counts.update(new_counts)

    # Only track stack classes
    st.session_state.last_detected = {k: counts.get(k, 0) for k in STACK_CLASSES}

# ---------------- DASHBOARD ----------------
def show_dashboard(counts):
    st.subheader("📊 Inventory Analysis")

    data = []

    for item, expected in EXPECTED.items():
        detected = counts.get(item, 0)
        missing = max(expected - detected, 0)
        extra = max(detected - expected, 0)

        data.append({
            "Component": item,
            "Expected": expected,
            "Detected": detected,
            "Missing": missing,
            "Extra": extra
        })

    df = pd.DataFrame(data)

    # Table
    st.dataframe(df, use_container_width=True)

    # Metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("📦 Total Detected", int(df["Detected"].sum()))

    with col2:
        st.metric("❌ Total Missing", int(df["Missing"].sum()))

    with col3:
        st.metric("⚠️ Total Extra", int(df["Extra"].sum()))

    # Chart
    st.subheader("📈 Distribution")
    st.bar_chart(df.set_index("Component")[["Detected"]])

    # Alerts
    st.subheader("🚨 Alerts")

    for _, row in df.iterrows():
        if row["Missing"] > 0:
            st.error(f"Missing {row['Component']} ({row['Detected']}/{row['Expected']})")
        elif row["Extra"] > 0:
            st.warning(f"Extra {row['Component']} ({row['Detected']}/{row['Expected']})")

    if df["Missing"].sum() == 0 and df["Extra"].sum() == 0:
        st.success("✅ Inventory Perfect")

# ---------------- RESET ----------------
if st.button("🔄 Reset Inventory"):
    st.session_state.total_counts = Counter()
    st.session_state.last_detected = Counter()
    st.success("Inventory Reset Successful")

# ---------------- CAMERA ----------------
if mode == "📷 Camera":
    run = st.toggle("Start Camera")

    if run:
        cap = cv2.VideoCapture(0)
        stframe = st.empty()

        frame_count = 0

        while run:
            ret, frame = cap.read()
            if not ret:
                st.error("Camera not working")
                break

            frame_count += 1

            if frame_count % FRAME_SKIP != 0:
                continue

            counts, img = detect(frame)

            # ✅ Selective stack
            update_stack_camera(counts)

            stframe.image(img, channels="BGR", use_container_width=True)
            show_dashboard(st.session_state.total_counts)

            time.sleep(0.03)

        cap.release()

# ---------------- UPLOAD ----------------
elif mode == "🖼 Upload":
    st.info("📌 Only IC, Capacitor, Ultrasonic are counted")

    file = st.file_uploader("Upload Image")

    if file:
        img_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
        frame = cv2.imdecode(img_bytes, 1)

        counts, img = detect(frame)

        # ✅ Only add selected classes
        filtered_counts = Counter({k: v for k, v in counts.items() if k in STACK_CLASSES})
        st.session_state.total_counts.update(filtered_counts)

        st.image(img, channels="BGR", use_container_width=True)
        show_dashboard(st.session_state.total_counts)