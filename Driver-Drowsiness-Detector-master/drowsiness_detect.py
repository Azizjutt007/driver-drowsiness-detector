"""
Real-Time Driver Drowsiness Detection System
---------------------------------------------
Detects eye closure (drowsiness) and yawning using MediaPipe's FaceLandmarker
(Tasks API), and triggers an audible alarm plus a logged event when the
driver shows signs of fatigue.

Usage:
    python drowsiness_detect.py
    python drowsiness_detect.py --camera 0 --ear-thresh 0.25 --closed-secs 1.5

Note: the first run will automatically download the face landmark model
(~5 MB, one-time) from Google's model repository.
"""

import argparse
import csv
import os
import time
import urllib.request
from datetime import datetime

import cv2
import numpy as np
import pygame
from scipy.spatial import distance

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision


# --------------------------------------------------------------------------
# Landmark indices (MediaPipe Face Landmarker, 478-point model)
# --------------------------------------------------------------------------
LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

# Mouth: top lip, bottom lip, left corner, right corner
MOUTH_TOP = 13
MOUTH_BOTTOM = 14
MOUTH_LEFT = 78
MOUTH_RIGHT = 308

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def ensure_model(model_path):
    """Download the face landmark model on first run if it isn't present yet."""
    if not os.path.exists(model_path):
        print(f"Downloading face landmark model to '{model_path}' (one-time, ~5 MB)...")
        os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, model_path)
        print("Model downloaded.")


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time driver drowsiness detector")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--ear-thresh", type=float, default=0.25, help="Eye Aspect Ratio threshold for closed eyes")
    parser.add_argument("--closed-secs", type=float, default=1.5, help="Seconds eyes must stay closed to trigger alarm")
    parser.add_argument("--mar-thresh", type=float, default=0.6, help="Mouth Aspect Ratio threshold for a yawn")
    parser.add_argument("--yawn-secs", type=float, default=1.2, help="Seconds mouth must stay open to count as a yawn")
    parser.add_argument("--alarm", default="audio/alert.wav", help="Path to alarm sound file")
    parser.add_argument("--log", default="logs/events.csv", help="Path to CSV event log")
    parser.add_argument("--no-log", action="store_true", help="Disable event logging")
    parser.add_argument("--model", default="face_landmarker.task", help="Path to the FaceLandmarker model file")
    return parser.parse_args()


def eye_aspect_ratio(eye_points):
    """Standard EAR formula (Soukupova & Cech, 2016)."""
    a = distance.euclidean(eye_points[1], eye_points[5])
    b = distance.euclidean(eye_points[2], eye_points[4])
    c = distance.euclidean(eye_points[0], eye_points[3])
    return (a + b) / (2.0 * c)


def mouth_aspect_ratio(top, bottom, left, right):
    """Vertical mouth opening relative to mouth width — used to detect yawns."""
    vertical = distance.euclidean(top, bottom)
    horizontal = distance.euclidean(left, right)
    return vertical / horizontal


def get_point(landmarks, index, w, h):
    lm = landmarks[index]
    return (int(lm.x * w), int(lm.y * h))


def get_points(landmarks, indices, w, h):
    return [get_point(landmarks, i, w, h) for i in indices]


class EventLogger:
    """Appends drowsiness/yawn events to a CSV file with timestamps."""

    def __init__(self, path, enabled=True):
        self.enabled = enabled
        self.path = path
        if self.enabled:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            is_new = not os.path.exists(path)
            self._file = open(path, "a", newline="")
            self._writer = csv.writer(self._file)
            if is_new:
                self._writer.writerow(["timestamp", "event", "detail"])

    def log(self, event, detail=""):
        if not self.enabled:
            return
        self._writer.writerow([datetime.now().isoformat(timespec="seconds"), event, detail])
        self._file.flush()

    def close(self):
        if self.enabled:
            self._file.close()


class AlarmPlayer:
    """Wraps pygame's mixer so a missing audio file doesn't crash the app."""

    def __init__(self, path):
        pygame.mixer.init()
        self.available = False
        try:
            pygame.mixer.music.load(path)
            self.available = True
        except Exception:
            print(f"[warning] Could not load alarm sound at '{path}'. Alarm will be silent.")

    def start(self):
        if self.available and not pygame.mixer.music.get_busy():
            pygame.mixer.music.play(-1)

    def stop(self):
        if self.available:
            pygame.mixer.music.stop()


def main():
    args = parse_args()

    ensure_model(args.model)

    alarm = AlarmPlayer(args.alarm)
    logger = EventLogger(args.log, enabled=not args.no_log)

    base_options = mp_python.BaseOptions(model_asset_path=args.model)
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
    )
    landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[error] Could not open camera index {args.camera}.")
        return

    eyes_closed_since = None
    mouth_open_since = None
    drowsy_alarm_active = False
    yawn_logged_this_event = False

    prev_time = time.time()
    start_time = time.time()
    print("Driver Drowsiness Detector running — press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[error] Failed to read from camera.")
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int((now - start_time) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.face_landmarks:
                landmarks = result.face_landmarks[0]

                left_eye = get_points(landmarks, LEFT_EYE_INDICES, w, h)
                right_eye = get_points(landmarks, RIGHT_EYE_INDICES, w, h)
                ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0

                mouth_top = get_point(landmarks, MOUTH_TOP, w, h)
                mouth_bottom = get_point(landmarks, MOUTH_BOTTOM, w, h)
                mouth_left = get_point(landmarks, MOUTH_LEFT, w, h)
                mouth_right = get_point(landmarks, MOUTH_RIGHT, w, h)
                mar = mouth_aspect_ratio(mouth_top, mouth_bottom, mouth_left, mouth_right)

                cv2.polylines(frame, [np.array(left_eye)], True, (0, 255, 0), 1)
                cv2.polylines(frame, [np.array(right_eye)], True, (0, 255, 0), 1)
                cv2.circle(frame, mouth_top, 2, (255, 200, 0), -1)
                cv2.circle(frame, mouth_bottom, 2, (255, 200, 0), -1)

                # --- Drowsiness (eye closure) ---
                if ear < args.ear_thresh:
                    if eyes_closed_since is None:
                        eyes_closed_since = now
                    closed_duration = now - eyes_closed_since

                    if closed_duration >= args.closed_secs:
                        if not drowsy_alarm_active:
                            drowsy_alarm_active = True
                            alarm.start()
                            logger.log("drowsiness_start", f"EAR={ear:.2f}")
                        cv2.rectangle(frame, (0, 0), (w, 50), (0, 0, 255), -1)
                        cv2.putText(frame, "DROWSINESS ALERT!", (10, 34),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                else:
                    if drowsy_alarm_active:
                        logger.log("drowsiness_end")
                    eyes_closed_since = None
                    drowsy_alarm_active = False
                    alarm.stop()

                # --- Yawning ---
                if mar > args.mar_thresh:
                    if mouth_open_since is None:
                        mouth_open_since = now
                        yawn_logged_this_event = False
                    open_duration = now - mouth_open_since

                    if open_duration >= args.yawn_secs:
                        cv2.putText(frame, "YAWN DETECTED", (10, h - 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                        if not yawn_logged_this_event:
                            logger.log("yawn", f"MAR={mar:.2f}")
                            yawn_logged_this_event = True
                else:
                    mouth_open_since = None

                cv2.putText(frame, f"EAR: {ear:.2f}", (w - 160, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                cv2.putText(frame, f"MAR: {mar:.2f}", (w - 160, 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            else:
                # No face detected — don't keep an alarm ringing on an empty frame
                eyes_closed_since = None
                mouth_open_since = None
                if drowsy_alarm_active:
                    logger.log("drowsiness_end", "face lost")
                drowsy_alarm_active = False
                alarm.stop()
                cv2.putText(frame, "No face detected", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.putText(frame, f"FPS: {fps:.0f}", (10, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            cv2.imshow("Driver Drowsiness Detector", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()
        logger.close()


if __name__ == "__main__":
    main()