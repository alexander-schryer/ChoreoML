"""
Phase 1: MediaPipe Pose visualization — 33 landmarks on video input.

Usage:
    python src/phase1/visualize_pose.py --video path/to/video.mp4
    python src/phase1/visualize_pose.py          # webcam fallback
"""

import argparse
import os
import sys

import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

LANDMARK_NAMES = {lm.value: lm.name for lm in mp_pose.PoseLandmark}

LANDMARK_DRAWING_SPEC = mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=4, circle_radius=4)
CONNECTION_DRAWING_SPEC = mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2)


def draw_landmark_indices(frame: np.ndarray, landmarks, h: int, w: int) -> None:
    for idx, lm in enumerate(landmarks.landmark):
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.putText(
            frame,
            str(idx),
            (cx + 5, cy - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 220, 255),
            1,
            cv2.LINE_AA,
        )


def process_video(source, output_path: str) -> None:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Error: cannot open source '{source}'")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    total_frames = 0
    detected_frames = 0

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            total_frames += 1

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb.flags.writeable = False
            results = pose.process(frame_rgb)
            frame_rgb.flags.writeable = True
            frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

            if results.pose_landmarks:
                detected_frames += 1
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=LANDMARK_DRAWING_SPEC,
                    connection_drawing_spec=CONNECTION_DRAWING_SPEC,
                )
                draw_landmark_indices(frame, results.pose_landmarks, h, w)

            cv2.putText(
                frame,
                f"Frame {total_frames} | Pose: {'YES' if results.pose_landmarks else 'NO'}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            writer.write(frame)
            cv2.imshow("MediaPipe Pose — 33 Landmarks", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Quit early by user.")
                break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    detection_rate = (detected_frames / total_frames * 100) if total_frames else 0
    print(f"\n--- Summary ---")
    print(f"Total frames:     {total_frames}")
    print(f"Pose detected:    {detected_frames} ({detection_rate:.1f}%)")
    print(f"Output saved to:  {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Visualize MediaPipe Pose 33 landmarks on video.")
    parser.add_argument("--video", type=str, default=None, help="Path to input video file (omit for webcam)")
    args = parser.parse_args()

    if args.video:
        source = args.video
        stem = os.path.splitext(os.path.basename(args.video))[0]
        output_path = os.path.join("output", f"{stem}_landmarks.mp4")
    else:
        print("No --video provided. Using webcam (device 0). Press q to quit.")
        source = 0
        output_path = os.path.join("output", "webcam_landmarks.mp4")

    process_video(source, output_path)


if __name__ == "__main__":
    main()
