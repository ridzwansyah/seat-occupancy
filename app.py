import os

import cv2
import streamlit as st
from ultralytics import YOLO

model = YOLO("models/best.pt")
source = os.getenv("CAMERA_URL", "test_video.mp4")  # RTSP link or video file

cap = cv2.VideoCapture(source)
screen, counts = st.empty(), st.empty()

if not cap.isOpened():
    st.error("Cannot open the video source. Check CAMERA_URL or add test_video.mp4.")

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        st.warning("No more frames, or the camera disconnected.")
        break
    result = model(frame, conf=0.35, verbose=False)[0]
    classes = result.boxes.cls.tolist()
    screen.image(result.plot(), channels="BGR")
    counts.write(f"Empty: {classes.count(0)} | Occupied: {classes.count(1)}")

cap.release()
