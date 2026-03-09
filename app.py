import streamlit as st
import cv2
import requests

st.title("Drowsiness Detection System")

run = st.button("Turn On Camera")

if run:
    cap = cv2.VideoCapture(0)
    frame_placeholder = st.empty()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Encode frame
        _, buffer = cv2.imencode(".jpg", frame)

        # Send to FastAPI
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            files={"file": buffer.tobytes()}
        )

        result = response.json()["prediction"]

        color = (0,255,0) if result=="Awake" else (0,0,255)

        cv2.putText(frame, result, (50,50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, color, 2)

        frame_placeholder.image(frame, channels="BGR")

    cap.release()