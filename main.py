import cv2
import mediapipe as mp
import pyautogui
import math
import os
import logging

# Suppress TensorFlow and MediaPipe warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
logging.getLogger('absl').setLevel('ERROR')

# Initialize camera and MediaPipe Hands
cap = cv2.VideoCapture(0)
hand_detector = mp.solutions.hands.Hands(static_image_mode=False,
                                         max_num_hands=1,
                                         min_detection_confidence=0.7)
drawing_utils = mp.solutions.drawing_utils

# Screen dimensions
screen_width, screen_height = pyautogui.size()
index_x = index_y = 0
click_cooldown = 0
dragging = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame_height, frame_width, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    output = hand_detector.process(rgb_frame)
    hands = output.multi_hand_landmarks

    thumb_x_frame = thumb_y_frame = None

    if hands:
        for hand in hands:
            drawing_utils.draw_landmarks(frame, hand)
            landmarks = hand.landmark

            for id, landmark in enumerate(landmarks):
                x = int(landmark.x * frame_width)
                y = int(landmark.y * frame_height)

                if id == 8:  # Index Finger Tip
                    cv2.circle(frame, (x, y), 10, (255, 0, 0), -1)
                    index_screen_x = screen_width / frame_width * x
                    index_screen_y = screen_height / frame_height * y
                    pyautogui.moveTo(index_screen_x, index_screen_y, duration=0.01)
                    index_x, index_y = x, y

                if id == 4:  # Thumb Tip
                    cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)
                    thumb_x_frame, thumb_y_frame = x, y

            # Click detection (distance between index and thumb)
            if thumb_x_frame is not None and click_cooldown == 0:
                distance = math.hypot(index_x - thumb_x_frame, index_y - thumb_y_frame)
                if distance < 40:  # Adjust threshold if needed
                    pyautogui.click()
                    click_cooldown = 15

            # Scroll gesture (Middle finger tip (id=12) higher than index)
            middle_y = landmarks[12].y * frame_height
            if abs(index_y - middle_y) > 50:  # Big vertical gap
                if index_y > middle_y:
                    pyautogui.scroll(-20)  # Scroll down
                else:
                    pyautogui.scroll(20)   # Scroll up

            # Drag gesture (Thumb and index very close for long press)
            if thumb_x_frame is not None:
                drag_distance = math.hypot(index_x - thumb_x_frame, index_y - thumb_y_frame)
                if drag_distance < 30 and not dragging:
                    pyautogui.mouseDown()
                    dragging = True
                elif drag_distance >= 40 and dragging:
                    pyautogui.mouseUp()
                    dragging = False

    if click_cooldown > 0:
        click_cooldown -= 1

    cv2.imshow('Virtual Mouse', frame)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
