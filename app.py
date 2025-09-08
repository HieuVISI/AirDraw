import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from PIL import Image
import time

st.set_page_config(page_title="Air Draw RGB", layout="wide")
st.title("✋ Air Drawing - Đổi màu bằng ngón cái")

# ---------- Cấu hình ----------
IMG_W, IMG_H = 640, 480
COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]  # BGR
DRAW_THICKNESS = 6
SMOOTHING = 0.7

# ---------- MediaPipe ----------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

TIP_IDS = [4, 8, 12, 16, 20]

def fingers_up(hand_landmarks, hand_label):
    lm = hand_landmarks.landmark
    fingers = [False]*5
    # Index, middle, ring, pinky
    fingers[1] = lm[8].y < lm[6].y
    fingers[2] = lm[12].y < lm[10].y
    fingers[3] = lm[16].y < lm[14].y
    fingers[4] = lm[20].y < lm[18].y
    # Thumb
    if hand_label == "Right":
        fingers[0] = lm[4].x < lm[3].x
    else:
        fingers[0] = lm[4].x > lm[3].x
    return fingers

# ---------- State giữ qua rerun ----------
if "canvas" not in st.session_state:
    st.session_state.canvas = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
if "color_idx" not in st.session_state:
    st.session_state.color_idx = 0
if "prev_thumb_state" not in st.session_state:
    st.session_state.prev_thumb_state = False
if "last_color_time" not in st.session_state:
    st.session_state.last_color_time = 0.0
if "prev_x" not in st.session_state:
    st.session_state.prev_x, st.session_state.prev_y = None, None

# ---------- App UI ----------
camera_frame = st.camera_input("📷 Bật camera để vẽ")

if camera_frame:
    # Lấy ảnh từ camera_input
    img = Image.open(camera_frame)
    frame = np.array(img.convert("RGB"))
    frame = cv2.resize(frame, (IMG_W, IMG_H))
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    # Mediapipe
    results = hands.process(frame)
    color = COLORS[st.session_state.color_idx]

    if results.multi_hand_landmarks:
        for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
            hand_label = "Right"
            if results.multi_handedness and i < len(results.multi_handedness):
                hand_label = results.multi_handedness[i].classification[0].label
            up = fingers_up(hand_landmarks, hand_label)
            thumb_up, index_up = up[0], up[1]
            others_up = up[2] or up[3] or up[4]
            h, w, _ = frame.shape
            ix, iy = int(hand_landmarks.landmark[8].x * w), int(hand_landmarks.landmark[8].y * h)

            # Vẽ nếu chỉ có ngón trỏ
            if index_up and (not up[0]) and (not others_up):
                if st.session_state.prev_x is None:
                    st.session_state.prev_x, st.session_state.prev_y = ix, iy
                cur_x = int(st.session_state.prev_x * SMOOTHING + ix * (1 - SMOOTHING))
                cur_y = int(st.session_state.prev_y * SMOOTHING + iy * (1 - SMOOTHING))
                cv2.line(st.session_state.canvas,
                         (st.session_state.prev_x, st.session_state.prev_y),
                         (cur_x, cur_y), color, DRAW_THICKNESS, cv2.LINE_AA)
                st.session_state.prev_x, st.session_state.prev_y = cur_x, cur_y
            else:
                st.session_state.prev_x, st.session_state.prev_y = None, None

            # Đổi màu khi ngón cái đưa lên
            now = time.time()
            if thumb_up and (not st.session_state.prev_thumb_state) and (now - st.session_state.last_color_time > 0.5):
                st.session_state.color_idx = (st.session_state.color_idx + 1) % len(COLORS)
                st.session_state.last_color_time = now
            st.session_state.prev_thumb_state = thumb_up

            mp_draw.draw_landmarks(frame_bgr, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            break

    # Ghép canvas lên frame
    gray_canvas = cv2.cvtColor(st.session_state.canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray_canvas, 10, 255, cv2.THRESH_BINARY)
    mask_inv = cv2.bitwise_not(mask)
    frame_bg = cv2.bitwise_and(frame_bgr, frame_bgr, mask=mask_inv)
    canvas_fg = cv2.bitwise_and(st.session_state.canvas, st.session_state.canvas, mask=mask)
    out = cv2.add(frame_bg, canvas_fg)

    # Hiển thị màu hiện tại
    cv2.rectangle(out, (10, 10), (70, 70), COLORS[st.session_state.color_idx], -1)

    st.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), channels="RGB")

# Nút xóa canvas
if st.button("Xóa canvas"):
    st.session_state.canvas = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
