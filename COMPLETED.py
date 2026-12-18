import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
import time
import matplotlib.pyplot as plt
import serial
import platform
import os

# ===============================
# PAGE SETUP
# ===============================
st.set_page_config(page_title="AI Smart Focus System", layout="wide")
st.title("🧠 AI Smart Focus & Productivity System")

# ===============================
# SERIAL CONNECTION
# ===============================
try:
    arduino = serial.Serial("COM4", 9600, timeout=1)
    time.sleep(2)
    serial_connected = True
except:
    serial_connected = False

# ===============================
# SESSION STATE INIT
# ===============================
if "ldr_percent" not in st.session_state:
    st.session_state.ldr_percent = 0

if "previous_ldr" not in st.session_state:
    st.session_state.previous_ldr = 0

if "hardware_history" not in st.session_state:
    st.session_state.hardware_history = []

if "start_time" not in st.session_state:
    st.session_state.start_time = time.time()

# ===============================
# SIDEBAR
# ===============================
run = st.sidebar.toggle("Start Camera")
alert_enabled = st.sidebar.checkbox("Enable Alert", True)

st.sidebar.subheader("⚙ System Status")
if serial_connected:
    st.sidebar.success("Arduino Connected")
else:
    st.sidebar.error("Arduino Not Connected")

st.sidebar.info("Camera Active" if run else "Camera Stopped")

# ===============================
# LAYOUT PLACEHOLDERS (FIXED)
# ===============================
col1, col2 = st.columns([2,1])

frame_window = col1.empty()
chart_placeholder = col1.empty()

metrics_placeholder = col2.empty()
feedback_placeholder = st.empty()
light_placeholder = st.empty()

# ===============================
# CAMERA SETUP
# ===============================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
cap = cv2.VideoCapture(0)

last_alert = 0

# ===============================
# MAIN LOOP
# ===============================
while run:

    ret, frame = cap.read()
    if not ret:
        st.error("Camera not working")
        break

    # ===============================
    # READ LDR
    # ===============================
    if serial_connected:
        try:
            while arduino.in_waiting:
                line = arduino.readline().decode().strip()
                try:
                    raw = float(line)
                    percent = int(np.interp(raw, [0,1023], [0,100]))

                    st.session_state.ldr_percent = int(
                        0.7 * st.session_state.ldr_percent + 0.3 * percent
                    )
                except:
                    pass
        except:
            pass

    # ===============================
    # LIGHT CHANGE DETECTION
    # ===============================
    light_message = ""

    if st.session_state.ldr_percent < st.session_state.previous_ldr - 3:
        light_message = "💡 Room light is decreasing. LED brightness adjusted."
    elif st.session_state.ldr_percent > st.session_state.previous_ldr + 3:
        light_message = "💡 Room light is increasing. LED brightness adjusted."

    st.session_state.previous_ldr = st.session_state.ldr_percent

    # ===============================
    # CAMERA PROCESSING
    # ===============================
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cam_brightness = int(np.interp(np.mean(gray), [0,255], [100,20]))

    focus_status = "No Face"

    if results.multi_face_landmarks:
        for face in results.multi_face_landmarks:
            nose = face.landmark[1]
            left = face.landmark[33]
            right = face.landmark[263]

            center = (left.x + right.x) / 2
            deviation = abs(nose.x - center)

            if deviation < 0.015:
                focus_status = "High"
            elif deviation < 0.04:
                focus_status = "Medium"
            else:
                focus_status = "Low"

    # ===============================
    # SEND DATA TO ARDUINO
    # ===============================
    focus_value = {"High":1, "Medium":2}.get(focus_status, 3)

    if serial_connected:
        try:
            arduino.write(f"{focus_value},{cam_brightness}\n".encode())
        except:
            pass

    # ===============================
    # ALERT
    # ===============================
    if alert_enabled and focus_status in ["Low","No Face"]:
        if time.time() - last_alert > 3:
            if platform.system() == "Windows":
                import winsound
                winsound.Beep(1800, 500)
            else:
                os.system('echo "\a"')
            last_alert = time.time()

    # ===============================
    # UPDATE CHART
    # ===============================
    focus_score = {"High":100, "Medium":70, "Low":30, "No Face":0}[focus_status]

    st.session_state.hardware_history.append(
        [st.session_state.ldr_percent,
         cam_brightness,
         focus_score]
    )

    if len(st.session_state.hardware_history) > 60:
        st.session_state.hardware_history.pop(0)

    data = np.array(st.session_state.hardware_history)

    fig, ax = plt.subplots()
    ax.plot(data[:,0], label="Room Light %")
    ax.plot(data[:,1], label="Camera Brightness %")
    ax.plot(data[:,2], label="Focus Score")
    ax.set_ylim(0,110)
    ax.legend()
    ax.set_title("Live System Metrics")
    ax.grid(True)

    chart_placeholder.pyplot(fig)

    # ===============================
    # UPDATE METRICS (NO STACKING)
    # ===============================
    with metrics_placeholder.container():
        st.metric("Focus", focus_status)
        st.metric("Room Light %", st.session_state.ldr_percent)
        st.metric("Camera Brightness %", cam_brightness)
        st.metric("Session Time (s)", int(time.time() - st.session_state.start_time))

    # ===============================
    # FEEDBACK (FIXED)
    # ===============================
    with feedback_placeholder.container():
        st.subheader("📢 System Feedback")

        if focus_status == "High":
            st.success("🔥 You're in Deep Focus Mode!")
        elif focus_status == "Medium":
            st.info("👍 Stay Consistent. You Got This.")
        elif focus_status == "Low":
            st.warning("⚠ Stay Focused! Avoid Distractions.")
        else:
            st.error("👀 No Face Detected. Come Back to Screen!")

    # ===============================
    # LIGHT MESSAGE (FIXED)
    # ===============================
    with light_placeholder.container():
        if light_message != "":
            st.info(light_message)

    cv2.putText(frame, f"Focus: {focus_status}", (30,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    frame_window.image(frame, channels="BGR")

cap.release()