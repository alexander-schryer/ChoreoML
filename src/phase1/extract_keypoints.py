"""
Phase 1: Hybrid keypoint extraction pipeline.
  YOLOv8-nano  → person detect + track (locks onto one subject)
  MediaPipe    → 33-landmark pose on the cropped subject region

Outputs per video:
  output/<stem>_keypoints.csv   — one row per frame, 33*4 columns (x,y,z,vis)
  output/<stem>_keypoints.npz   — arrays: keypoints(N,33,4), timestamps, detected mask

Usage:
    python src/phase1/extract_keypoints.py --video path/to/video.mp4
    python src/phase1/extract_keypoints.py --video path/to/video.mp4 --preview
    python src/phase1/extract_keypoints.py --video path/to/video.mp4 --center-weight 0.5
"""

import argparse
import csv
import os
import sys
import urllib.request
import warnings
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)
from ultralytics import YOLO

# MediaPipe uses a protobuf 4.x deprecated API internally; suppress until fixed upstream.
warnings.filterwarnings("ignore", message="SymbolDatabase.GetPrototype", category=UserWarning)

# BlazePose 33-landmark names (stable across MediaPipe versions)
LANDMARK_NAMES = [
    "NOSE", "LEFT_EYE_INNER", "LEFT_EYE", "LEFT_EYE_OUTER",
    "RIGHT_EYE_INNER", "RIGHT_EYE", "RIGHT_EYE_OUTER",
    "LEFT_EAR", "RIGHT_EAR", "MOUTH_LEFT", "MOUTH_RIGHT",
    "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST", "LEFT_PINKY", "RIGHT_PINKY",
    "LEFT_INDEX", "RIGHT_INDEX", "LEFT_THUMB", "RIGHT_THUMB",
    "LEFT_HIP", "RIGHT_HIP", "LEFT_KNEE", "RIGHT_KNEE",
    "LEFT_ANKLE", "RIGHT_ANKLE", "LEFT_HEEL", "RIGHT_HEEL",
    "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX",
]

MODEL_PATH = "pose_landmarker_full.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)


def _ensure_model():
    if not Path(MODEL_PATH).exists():
        print(f"Downloading pose model → {MODEL_PATH} ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("  Done.")

CSV_HEADER = (
    ["frame", "timestamp_s", "subject_id", "detected"]
    + [f"{name}_{axis}" for name in LANDMARK_NAMES for axis in ("x", "y", "z", "vis")]
)

NAN_ROW = [float("nan")] * (33 * 4)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def score_subject(box, frame_w, frame_h, center_weight=0.7):
    """
    Composite score for a detection: blends centre-proximity and bounding-box
    area.  Returns a value in [0, 1]; higher = more likely main subject.

    center_weight=0.7 favours whoever is centre-stage.  Set to 0.5 for equal
    weighting, or lower to prefer the largest person regardless of position.
    """
    x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
    cx, cy = frame_w / 2, frame_h / 2
    box_cx = (x1 + x2) / 2
    box_cy = (y1 + y2) / 2

    max_dist = ((frame_w / 2) ** 2 + (frame_h / 2) ** 2) ** 0.5
    dist = ((box_cx - cx) ** 2 + (box_cy - cy) ** 2) ** 0.5
    center_score = 1.0 - dist / max_dist

    area_score = (x2 - x1) * (y2 - y1) / (frame_w * frame_h)

    return center_weight * center_score + (1.0 - center_weight) * area_score


def interactive_select(frame, boxes_ids):
    """
    Pause on a frame showing all detected boxes and wait for the user to click
    on the main subject.  Returns the track_id of the clicked box, or None if
    ESC is pressed without a selection.
    """
    vis = frame.copy()
    for b in boxes_ids:
        x1, y1, x2, y2, tid = int(b[0]), int(b[1]), int(b[2]), int(b[3]), b[4]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 255), 2)
        cv2.putText(vis, f"ID {tid}", (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
    cv2.putText(vis, "Click on the main subject  |  ESC to auto-select",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    selected = [None]

    def on_click(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            for b in boxes_ids:
                if b[0] <= x <= b[2] and b[1] <= y <= b[3]:
                    selected[0] = int(b[4])
                    break

    win = "Select Subject"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_click)
    while selected[0] is None:
        cv2.imshow(win, vis)
        key = cv2.waitKey(30) & 0xFF
        if key == 27:  # ESC → fall through to auto-select
            break
    cv2.destroyWindow(win)
    return selected[0]


def padded_crop(frame, box, pad):
    """Crop frame to bounding box + padding; return (crop, abs_box)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1 = max(0, int(x1 - pad * bw))
    y1 = max(0, int(y1 - pad * bh))
    x2 = min(w, int(x2 + pad * bw))
    y2 = min(h, int(y2 + pad * bh))
    return frame[y1:y2, x1:x2], (x1, y1, x2, y2)


def landmarks_to_row(landmarks, abs_box, frame_w, frame_h):
    """Map crop-relative landmark coords to full-frame normalised coords."""
    cx1, cy1, cx2, cy2 = abs_box
    cw, ch = cx2 - cx1, cy2 - cy1
    row = []
    for lm in landmarks:
        row += [
            (cx1 + lm.x * cw) / frame_w,
            (cy1 + lm.y * ch) / frame_h,
            float(lm.z),
            float(lm.visibility) if lm.visibility is not None else 1.0,
        ]
    return row


def find_box_by_id(boxes_ids, track_id):
    for b in boxes_ids:
        if b[4] == track_id:
            return (b[0], b[1], b[2], b[3])
    return None


# ---------------------------------------------------------------------------
# Main processing loop
# ---------------------------------------------------------------------------

def process(video_path, out_dir, center_weight, pad, preview, select_mode=False,
            warmup_frames=30, relock_patience=45):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"Cannot open: {video_path}")

    fps      = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_w  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    os.makedirs(out_dir, exist_ok=True)
    stem     = Path(video_path).stem
    csv_path = os.path.join(out_dir, f"{stem}_keypoints.csv")
    npz_path = os.path.join(out_dir, f"{stem}_keypoints.npz")

    _ensure_model()
    yolo = YOLO("yolov8n.pt")  # ~6 MB, auto-downloaded on first run

    target_id           = None
    candidate_scores    = {}   # track_id -> [score, ...] during warmup
    warmup_seen         = 0    # detection-frames counted toward warmup
    consecutive_missing = 0
    rows                = []
    kp_frames           = []
    frame_indices       = []
    timestamps          = []
    detected_mask       = []

    pose_options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    with PoseLandmarker.create_from_options(pose_options) as landmarker:

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            ts = frame_idx / fps

            # --- YOLO tracking ---
            yolo_res = yolo.track(frame, persist=True, classes=[0], verbose=False)[0]

            boxes_ids = []
            if (yolo_res.boxes is not None
                    and yolo_res.boxes.id is not None):
                for box, tid in zip(
                    yolo_res.boxes.xyxy.cpu().numpy(),
                    yolo_res.boxes.id.cpu().numpy().astype(int),
                ):
                    boxes_ids.append((box[0], box[1], box[2], box[3], int(tid)))

            # --- Subject selection / re-lock ---
            if target_id is None:
                if boxes_ids:
                    if select_mode:
                        # Pause and let the user click on the main subject.
                        # Falls back to auto-select (best scorer) if ESC is pressed.
                        clicked = interactive_select(frame, boxes_ids)
                        if clicked is not None:
                            target_id = clicked
                        else:
                            target_id = max(
                                boxes_ids,
                                key=lambda b: score_subject(b, frame_w, frame_h, center_weight)
                            )[4]
                        print(f"  Locked onto subject ID {target_id} "
                              f"({'user-selected' if clicked is not None else 'auto-selected'}) "
                              f"at frame {frame_idx}")
                        consecutive_missing = 0
                    else:
                        # Warmup: accumulate per-frame scores over warmup_frames detection
                        # events, then select by MEAN score with a minimum appearances
                        # threshold. Mean prevents a background dancer detected from frame
                        # 0 from winning purely by appearing more often than the lead.
                        warmup_seen += 1
                        for b in boxes_ids:
                            s = score_subject(b, frame_w, frame_h, center_weight)
                            candidate_scores.setdefault(b[4], []).append(s)
                        if warmup_seen >= warmup_frames:
                            min_appearances = max(1, warmup_frames // 3)
                            eligible = {
                                tid: scores
                                for tid, scores in candidate_scores.items()
                                if len(scores) >= min_appearances
                            }
                            pool = eligible if eligible else candidate_scores
                            target_id = max(pool, key=lambda t: sum(pool[t]) / len(pool[t]))
                            winner_scores = pool[target_id]
                            print(f"  Locked onto subject ID {target_id} "
                                  f"(mean={sum(winner_scores)/len(winner_scores):.3f}, "
                                  f"appearances={len(winner_scores)}/{warmup_frames}, "
                                  f"center_weight={center_weight:.2f}) at frame {frame_idx}")
                            candidate_scores.clear()
                            consecutive_missing = 0

            # After lock: detect extended absence and trigger re-selection
            target_box = find_box_by_id(boxes_ids, target_id) if target_id is not None else None
            if target_id is not None:
                if target_box is None:
                    consecutive_missing += 1
                    if consecutive_missing > relock_patience:
                        print(f"  Subject ID {target_id} absent for {relock_patience} frames "
                              f"— re-selecting at frame {frame_idx}")
                        target_id        = None
                        candidate_scores = {}
                        warmup_seen      = 0
                        consecutive_missing = 0
                else:
                    consecutive_missing = 0

            # --- MediaPipe on crop ---
            lm_data  = list(NAN_ROW)
            detected = False

            if target_box is not None:
                crop, abs_box = padded_crop(frame, target_box, pad)
                if crop.size > 0:
                    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    result = landmarker.detect_for_video(mp_image, int(ts * 1000))
                    if result.pose_landmarks:
                        detected = True
                        lm_data  = landmarks_to_row(
                            result.pose_landmarks[0], abs_box, frame_w, frame_h
                        )

            rows.append(
                [frame_idx, round(ts, 4), target_id if target_id is not None else -1,
                 int(detected)] + lm_data
            )
            kp_frames.append(np.array(lm_data, dtype=np.float32).reshape(33, 4))
            frame_indices.append(frame_idx)
            timestamps.append(ts)
            detected_mask.append(detected)

            # --- Optional preview ---
            if preview:
                vis = frame.copy()
                if target_box is not None:
                    x1, y1, x2, y2 = (int(v) for v in target_box)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 255), 2)
                    cv2.putText(vis, f"ID {target_id}", (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
                if detected:
                    for i in range(0, len(lm_data), 4):
                        fx, fy = lm_data[i], lm_data[i + 1]
                        if not np.isnan(fx):
                            cv2.circle(vis,
                                       (int(fx * frame_w), int(fy * frame_h)),
                                       3, (0, 255, 0), -1)
                label = "DETECTED" if detected else "MISSING"
                cv2.putText(vis,
                            f"Frame {frame_idx}/{total}  [{label}]",
                            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow("Extraction Preview", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Quit early by user.")
                    break

            frame_idx += 1
            if frame_idx % 200 == 0:
                rate = sum(detected_mask) / len(detected_mask) * 100
                print(f"  {frame_idx:>5}/{total} frames  |  detection {rate:.1f}%")

    cap.release()
    cv2.destroyAllWindows()

    # --- Save CSV ---
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        writer.writerows(rows)

    # --- Save NPZ ---
    np.savez_compressed(
        npz_path,
        keypoints     = np.array(kp_frames,     dtype=np.float32),  # (N, 33, 4)
        frame_indices = np.array(frame_indices,  dtype=np.int32),
        timestamps    = np.array(timestamps,     dtype=np.float32),
        detected      = np.array(detected_mask,  dtype=bool),
    )

    n          = len(detected_mask)
    det_rate   = sum(detected_mask) / n * 100 if n else 0
    print(f"\n--- Summary ---")
    print(f"Total frames   : {n}")
    print(f"Pose detected  : {sum(detected_mask)} ({det_rate:.1f}%)")
    print(f"CSV  → {csv_path}")
    print(f"NPZ  → {npz_path}")


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Hybrid YOLOv8 + MediaPipe keypoint extractor."
    )
    parser.add_argument("--video",           required=True,
                        help="Path to input video")
    parser.add_argument("--center-weight",   type=float, default=0.7,
                        help="Weight for centre-proximity vs box area when scoring "
                             "candidates (0=area only, 1=centre only, default: 0.7)")
    parser.add_argument("--warmup-frames",   type=int, default=30,
                        help="Detection-frames to observe before locking onto a subject "
                             "(default: 30)")
    parser.add_argument("--relock-patience", type=int, default=45,
                        help="Consecutive missing frames before re-selecting subject "
                             "(default: 45)")
    parser.add_argument("--pad",             type=float, default=0.15,
                        help="Bounding box padding fraction (default: 0.15)")
    parser.add_argument("--out",             default="output",
                        help="Output directory (default: output/)")
    parser.add_argument("--preview",         action="store_true",
                        help="Show live preview window while processing")
    parser.add_argument("--select",          action="store_true",
                        help="Pause on the first detected frame and click to choose "
                             "the main subject (most reliable; ESC falls back to auto)")
    args = parser.parse_args()

    process(args.video, args.out, args.center_weight, args.pad, args.preview,
            args.select, args.warmup_frames, args.relock_patience)


if __name__ == "__main__":
    main()
