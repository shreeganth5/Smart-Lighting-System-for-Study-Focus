import cv2
import mediapipe as mp
import numpy as np
import sys
from collections import deque

# ================= CAMERA =================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera not detected")
    sys.exit()

# ================= MEDIAPIPE =================
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ================= VARIABLES =================
current_brightness = 70
focus_buffer = deque(maxlen=5)  # smoothing focus

print("🚀 SMART LIGHT SYSTEM STARTED — Press Q to exit")

# ================= FUNCTIONS =================

def calculate_blink_ratio(landmarks, w, h):
    eye = [33, 160, 158, 133, 153, 144]
    pts = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in eye])
    vertical = np.linalg.norm(pts[1] - pts[5])
    horizontal = np.linalg.norm(pts[0] - pts[3])
    return vertical / (horizontal + 1e-6)

def calculate_head_turn(landmarks):
    # 0 = center, higher = turned
    return abs(landmarks[1].x - 0.5)

# ================= MAIN LOOP =================

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # ---------------------------------------
    # ROOM LIGHT DETECTION
    # ---------------------------------------
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    avg_light = np.mean(gray)
    room_brightness = np.interp(avg_light, [0, 255], [100, 40])

    # ---------------------------------------
    # FACE DETECTION
    # ---------------------------------------
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    focus_state = "NO FACE"
    focus_adjust = 0
    color_temp = 3500

    if results.multi_face_landmarks:

        lm = results.multi_face_landmarks[0].landmark

        head_turn = calculate_head_turn(lm)
        blink_ratio = calculate_blink_ratio(lm, w, h)

        # -----------------------------
        # IMPROVED CLEAR CONDITIONS
        # -----------------------------

        # HIGH → Head centered + eyes open properly
        if head_turn < 0.05 and blink_ratio > 0.23:
            focus_buffer.append(2)

        # MEDIUM → Slight head movement
        elif head_turn < 0.12:
            focus_buffer.append(1)

        # LOW → Head turned away
        else:
            focus_buffer.append(0)

        avg_focus = int(np.mean(focus_buffer))

        if avg_focus == 2:
            focus_state = "HIGH"
            focus_adjust = -15
            color_temp = 6000

        elif avg_focus == 1:
            focus_state = "MEDIUM"
            focus_adjust = 0
            color_temp = 5000

        else:
            focus_state = "LOW"
            focus_adjust = +15
            color_temp = 4000

    # ---------------------------------------
    # BRIGHTNESS COMBINATION
    # ---------------------------------------
    target = room_brightness + focus_adjust
    target = max(30, min(100, target))

    current_brightness += (target - current_brightness) * 0.15
    brightness = int(current_brightness)

    # ---------------------------------------
    # DISPLAY
    # ---------------------------------------
    cv2.putText(frame, f"Focus: {focus_state}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.putText(frame, f"Head Turn: {head_turn:.3f}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

    cv2.putText(frame, f"Blink Ratio: {blink_ratio:.3f}", (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

    cv2.putText(frame, f"Brightness: {brightness}%", (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

    cv2.putText(frame, f"Color Temp: {color_temp}K", (20, 170),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

    cv2.imshow("Smart Focus Light System", frame)

    print(f"💡 {brightness}% | {color_temp}K | Focus: {focus_state}")

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("✅ SYSTEM SHUTDOWN COMPLETE")
