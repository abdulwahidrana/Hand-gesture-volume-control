"""Hand Gesture Volume Controller for macOS.

Uses OpenCV for webcam capture, MediaPipe for hand tracking, NumPy for
distance/volume mapping, and AppleScript to control macOS system volume.
"""

from __future__ import annotations

import os
import platform
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np


THUMB_TIP_ID = 4
INDEX_TIP_ID = 8

# Tune these if your camera distance or hand size differs significantly.
MIN_PINCH_DISTANCE = 25.0
MAX_OPEN_DISTANCE = 220.0

VOLUME_MIN = 0
VOLUME_MAX = 100
VOLUME_UPDATE_INTERVAL_SECONDS = 0.08


@dataclass
class FingerPoints:
    """Pixel coordinates for the thumb and index fingertips."""

    thumb_tip: tuple[int, int]
    index_tip: tuple[int, int]


def calculate_distance(point_a: tuple[int, int], point_b: tuple[int, int]) -> float:
    """Return the Euclidean distance between two 2D points."""
    return float(np.linalg.norm(np.array(point_a) - np.array(point_b)))


def map_distance_to_volume(
    distance: float,
    min_distance: float = MIN_PINCH_DISTANCE,
    max_distance: float = MAX_OPEN_DISTANCE,
) -> int:
    """Map fingertip distance to macOS volume percentage from 0 to 100."""
    clipped_distance = float(np.clip(distance, min_distance, max_distance))
    volume = np.interp(
        clipped_distance,
        [min_distance, max_distance],
        [VOLUME_MIN, VOLUME_MAX],
    )
    return int(round(volume))


def apply_gesture_volume_rules(distance: float, mapped_volume: int) -> int:
    """Force mute/max volume for clear pinch and wide-open gestures."""
    if distance <= MIN_PINCH_DISTANCE:
        return VOLUME_MIN
    if distance >= MAX_OPEN_DISTANCE:
        return VOLUME_MAX
    return mapped_volume


def set_macos_volume(volume: int) -> None:
    """Set macOS output volume using AppleScript."""
    safe_volume = int(np.clip(volume, VOLUME_MIN, VOLUME_MAX))
    os.system(f'osascript -e "set volume output volume {safe_volume}"')


def get_finger_points(
    hand_landmarks: object,
    frame_width: int,
    frame_height: int,
) -> FingerPoints:
    """Extract thumb/index fingertip coordinates from MediaPipe landmarks."""
    landmarks = hand_landmarks.landmark

    thumb = landmarks[THUMB_TIP_ID]
    index = landmarks[INDEX_TIP_ID]

    thumb_point = (int(thumb.x * frame_width), int(thumb.y * frame_height))
    index_point = (int(index.x * frame_width), int(index.y * frame_height))

    return FingerPoints(thumb_tip=thumb_point, index_tip=index_point)


def draw_volume_bar(frame: np.ndarray, volume: int) -> None:
    """Draw a vertical volume bar and percentage text on the frame."""
    bar_x1, bar_y1 = 40, 140
    bar_x2, bar_y2 = 75, 420
    fill_y = int(np.interp(volume, [VOLUME_MIN, VOLUME_MAX], [bar_y2, bar_y1]))

    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (255, 255, 255), 2)
    cv2.rectangle(frame, (bar_x1, fill_y), (bar_x2, bar_y2), (0, 200, 0), cv2.FILLED)

    cv2.putText(
        frame,
        f"{volume}%",
        (25, 455),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
    )


def draw_finger_controls(
    frame: np.ndarray,
    finger_points: FingerPoints,
    distance: float,
) -> None:
    """Draw thumb/index points, connecting line, and distance label."""
    thumb = finger_points.thumb_tip
    index = finger_points.index_tip
    center = ((thumb[0] + index[0]) // 2, (thumb[1] + index[1]) // 2)

    cv2.circle(frame, thumb, 10, (255, 0, 255), cv2.FILLED)
    cv2.circle(frame, index, 10, (255, 0, 255), cv2.FILLED)
    cv2.line(frame, thumb, index, (255, 0, 255), 3)
    cv2.circle(frame, center, 8, (0, 255, 255), cv2.FILLED)

    cv2.putText(
        frame,
        f"Distance: {int(distance)}",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
    )


def draw_fps(frame: np.ndarray, fps: float) -> None:
    """Draw the current frames-per-second counter."""
    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2,
    )


def open_webcam(camera_index: int = 0) -> Optional[cv2.VideoCapture]:
    """Open the webcam and return None if it is unavailable."""
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        print("Error: Webcam not found or could not be opened.")
        return None
    return capture


def run_volume_controller() -> None:
    """Start the real-time hand gesture volume controller."""
    if platform.system() != "Darwin":
        print("Warning: Volume control uses AppleScript and only works on macOS.")

    capture = open_webcam()
    if capture is None:
        return

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils

    previous_time = time.time()
    last_volume = -1
    last_volume_update = 0.0

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    ) as hands:
        while True:
            success, frame = capture.read()
            if not success:
                print("Warning: Could not read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            frame_height, frame_width, _ = frame.shape

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            current_time = time.time()
            fps = 1 / max(current_time - previous_time, 1e-6)
            previous_time = current_time

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                )

                finger_points = get_finger_points(hand_landmarks, frame_width, frame_height)
                distance = calculate_distance(finger_points.thumb_tip, finger_points.index_tip)
                mapped_volume = map_distance_to_volume(distance)
                volume = apply_gesture_volume_rules(distance, mapped_volume)

                draw_finger_controls(frame, finger_points, distance)
                draw_volume_bar(frame, volume)

                should_update_volume = (
                    volume != last_volume
                    and current_time - last_volume_update >= VOLUME_UPDATE_INTERVAL_SECONDS
                )
                if should_update_volume:
                    set_macos_volume(volume)
                    last_volume = volume
                    last_volume_update = current_time
            else:
                cv2.putText(
                    frame,
                    "No hand detected",
                    (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 0, 255),
                    2,
                )
                draw_volume_bar(frame, max(last_volume, 0))

            draw_fps(frame, fps)

            cv2.imshow("Hand Gesture Volume Controller", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_volume_controller()