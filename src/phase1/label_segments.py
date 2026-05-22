"""
Phase 1: Interactive dance-move segment labeler.

Plays a video with the extracted skeleton overlaid.  Navigate frame-by-frame
or in real time and mark the start/end of each dance move.

Usage:
    python src/phase1/label_segments.py \\
        --video "videos/JENNIE - 'SOLO' CHOREOGRAPHY UNEDITED VERSION.mp4" \\
        --npz   "output/JENNIE - 'SOLO' CHOREOGRAPHY UNEDITED VERSION_keypoints.npz"

Key bindings (also shown on screen):
    Space      play / pause
    <- / ->    step one frame
    [          mark segment start
    ]          mark segment end  (prompts for label in terminal)
    u          undo last segment
    s          save CSV and quit
    q          quit without saving

Output:
    output/<stem>_labels.csv   columns: start_frame, end_frame, label
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

# BlazePose 33-landmark connections (index pairs)
_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),
    (9,10),(11,12),(11,13),(13,15),(15,17),(15,19),(15,21),(17,19),
    (12,14),(14,16),(16,18),(16,20),(16,22),(18,20),
    (11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28),
    (27,29),(28,30),(29,31),(30,32),(27,31),(28,32),
]

_GREEN  = (0, 220, 0)
_WHITE  = (255, 255, 255)
_YELLOW = (0, 220, 220)
_RED    = (0, 60, 220)
_GRAY   = (160, 160, 160)


def _draw_skeleton(frame, keypoints_row):
    """Draw 33-landmark skeleton on frame.  keypoints_row: (33, 4) float32."""
    h, w = frame.shape[:2]
    kp = keypoints_row  # (33, 4)  x, y are in [0,1]

    # connections
    for a, b in _CONNECTIONS:
        xa, ya = kp[a, 0], kp[a, 1]
        xb, yb = kp[b, 0], kp[b, 1]
        if not (np.isfinite(xa) and np.isfinite(xb)):
            continue
        cv2.line(frame,
                 (int(xa * w), int(ya * h)),
                 (int(xb * w), int(yb * h)),
                 _WHITE, 1, cv2.LINE_AA)

    # joints
    for i in range(33):
        x, y = kp[i, 0], kp[i, 1]
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        cv2.circle(frame, (int(x * w), int(y * h)), 3, _GREEN, -1, cv2.LINE_AA)


def _hud(frame, frame_idx, total, playing, mark_start, segments):
    """Render HUD text onto frame (modifies in-place)."""
    h, w = frame.shape[:2]
    lines = [
        f"Frame {frame_idx}/{total - 1}",
        f"{'[PLAYING]' if playing else '[PAUSED] '}",
        f"Mark start: {mark_start if mark_start is not None else '--'}",
        f"Segments saved: {len(segments)}",
        "",
        "Space=play/pause  [=start  ]=end",
        "u=undo  s=save+quit  q=quit",
    ]
    y = 20
    for line in lines:
        cv2.putText(frame, line, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, _GRAY, 1, cv2.LINE_AA)
        y += 18

    if mark_start is not None:
        cv2.putText(frame, f"[  ({mark_start})", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, _YELLOW, 1, cv2.LINE_AA)


def run(video_path: Path, npz_path: Path, out_csv: Path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0

    data      = np.load(npz_path)
    keypoints = data["keypoints"]   # (N, 33, 4)  raw frame-normalized

    # Build frame_index → row index lookup
    frame_to_row = {int(fi): i for i, fi in enumerate(data["frame_indices"])}

    segments: list[dict] = []   # [{start, end, label}, ...]
    mark_start = None
    playing    = False
    frame_idx  = 0

    cv2.namedWindow("Labeler", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Labeler", 960, 540)

    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            frame = np.zeros((540, 960, 3), dtype=np.uint8)

        # Skeleton overlay
        row_idx = frame_to_row.get(frame_idx)
        if row_idx is not None:
            _draw_skeleton(frame, keypoints[row_idx])

        # Highlight segment-start mark region
        if mark_start is not None and mark_start <= frame_idx:
            overlay = frame.copy()
            h, w = frame.shape[:2]
            cv2.rectangle(overlay, (0, 0), (w, h), _YELLOW, -1)
            cv2.addWeighted(overlay, 0.07, frame, 0.93, 0, frame)

        _hud(frame, frame_idx, total_frames, playing, mark_start, segments)
        cv2.imshow("Labeler", frame)

        # Delay: real-time when playing, wait for keypress when paused
        delay = max(1, int(1000 / fps)) if playing else 0
        key   = cv2.waitKey(delay) & 0xFF

        if playing and key == 255:
            # No key pressed — advance frame
            if frame_idx < total_frames - 1:
                frame_idx += 1
            else:
                playing = False
            continue

        if key == ord('q'):
            print("Quit without saving.")
            break

        elif key == ord('s'):
            _save(segments, out_csv)
            print(f"Saved {len(segments)} segments to {out_csv}")
            break

        elif key == ord(' '):
            playing = not playing

        elif key == 81 or key == 2424832 % 256:  # left arrow (Linux / Windows)
            frame_idx  = max(0, frame_idx - 1)
            playing    = False

        elif key == 83 or key == 2555904 % 256:  # right arrow
            frame_idx  = min(total_frames - 1, frame_idx + 1)
            playing    = False

        elif key == ord('['):
            mark_start = frame_idx
            print(f"  Start marked at frame {mark_start}")

        elif key == ord(']'):
            if mark_start is None:
                print("  Press [ first to mark a start frame.")
            elif frame_idx <= mark_start:
                print("  End frame must be after start frame.")
            else:
                label = input(f"  Label for frames {mark_start}–{frame_idx}: ").strip()
                if label:
                    segments.append({"start": mark_start, "end": frame_idx, "label": label})
                    print(f"  Saved: {label!r}  ({mark_start}–{frame_idx})")
                    mark_start = None
                else:
                    print("  Empty label — segment discarded.")

        elif key == ord('u'):
            if segments:
                removed = segments.pop()
                print(f"  Undone: {removed['label']!r}  ({removed['start']}–{removed['end']})")
            else:
                print("  Nothing to undo.")

        if playing and key == 255:
            pass
        elif playing:
            frame_idx = min(total_frames - 1, frame_idx + 1)
            if frame_idx == total_frames - 1:
                playing = False

    cap.release()
    cv2.destroyAllWindows()


def _save(segments, out_csv: Path):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["start_frame", "end_frame", "label"])
        writer.writeheader()
        for seg in segments:
            writer.writerow({"start_frame": seg["start"],
                             "end_frame":   seg["end"],
                             "label":       seg["label"]})


def main():
    parser = argparse.ArgumentParser(description="Interactive dance segment labeler")
    parser.add_argument("--video", required=True, help="Path to source video")
    parser.add_argument("--npz",   required=True,
                        help="Path to *_keypoints.npz (raw, for skeleton overlay)")
    parser.add_argument("--out",   default=None,
                        help="Output CSV path (default: output/<stem>_labels.csv)")
    args = parser.parse_args()

    video_path = Path(args.video)
    npz_path   = Path(args.npz)

    if args.out:
        out_csv = Path(args.out)
    else:
        stem    = npz_path.stem.replace("_keypoints", "")
        out_csv = npz_path.parent / f"{stem}_labels.csv"

    print(f"Video : {video_path}")
    print(f"NPZ   : {npz_path}")
    print(f"Output: {out_csv}")
    print()

    run(video_path, npz_path, out_csv)


if __name__ == "__main__":
    main()
