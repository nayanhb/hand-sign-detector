import time
import cv2
import mediapipe as mp
import numpy as np
import os
import joblib


from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # Index
    (5, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),# Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17),                              # Palm base
]


def draw_hand(frame, landmarks):
    h, w, _ = frame.shape
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
    for x, y in pts:
        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)


def extract_points(hand_lms, frame_shape):
    h, w, _ = frame_shape

    points = np.array([
        [lm.x * w, lm.y * h]
        for lm in hand_lms
    ], dtype=np.float32)

    # moving the point relative to the origin(wrist)
    origin = points[0]  
    points = points - origin

    mid_base = points[9]
    
    # normalising the position so that 
    # the size of the hand doesn't matter
    scale = np.linalg.norm(mid_base)
    if scale < 1e-6:
        return None
    points = np.divide(points,scale)

    # rotating the position os the fingers
    # to work properly even the hand is side ways
    theta = np.atan2(mid_base[1], mid_base[0])
    sin, cos = np.sin(theta), np.cos(theta)
    R = np.array([
        [cos, -sin],
        [sin, cos]
    ], dtype=np.float32)
    points = points@R

    return points

def main():
    model_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "hand_sign_knn.pkl"
    )
    model = joblib.load(model_path)

    LABELS = {
        0: "None",
        1: "Red",
        2: "Blue"
    }

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open camera (index 0).")
        return

    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    
    start_time = time.monotonic()

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read frame from camera.")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp_ms = int((time.monotonic() - start_time) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.hand_landmarks:
                for hand_lms in result.hand_landmarks:
                    # draw_hand(frame, hand_lms)

                    idx_tip = hand_lms[8]
                    mid_tip = hand_lms[12]
                    cv2.putText(
                        frame,
                        f"Idx: ({idx_tip.x:.2f},{idx_tip.y:.2f}) Mid: ({mid_tip.x:.2f},{mid_tip.y:.2f})",
                        (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                    )
                    
                    points = extract_points(hand_lms,frame.shape)
                    if points is None:
                        continue

                    sample = points.flatten().reshape(1, -1)
                    prediction = model.predict(sample)
                    predicted_label = LABELS[prediction[0]]
                    cv2.putText(
                        frame,
                        predicted_label,
                        (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (255, 0, 0),
                        2
                    )
                    if predicted_label != "None":
                        h, w, _ = frame.shape
                        
                        x = (int(idx_tip.x * w) + int(mid_tip.x * w)) // 2
                        y = (int(idx_tip.y * h) + int(mid_tip.y * h)) //2
                        if predicted_label == "Red":
                            cv2.circle(frame, (x, y), 10, (0, 0, 255), -1)
                        if predicted_label == "Blue":
                            cv2.circle(frame, (x, y), 25, (255, 0, 0), -1)

            cv2.imshow("Hand Sign Starter", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
