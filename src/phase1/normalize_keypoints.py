"""
Phase 1: Keypoint normalization — hip-center translation + adaptive scale.

Reads *_keypoints.npz produced by extract_keypoints.py and writes
*_keypoints_norm.npz with body-proportional, position-invariant coordinates.

Normalization:
  Translation : subtract hip midpoint (mean of LEFT_HIP, RIGHT_HIP — idx 23, 24)
  Scale       : max(shoulder_width, torso_height), where
                  shoulder_width = ||LEFT_SHOULDER - RIGHT_SHOULDER||   (idx 11, 12)
                  torso_height   = ||shoulder_midpoint - hip_midpoint||
                Using the max of both makes the scale robust when the dancer
                turns sideways and the shoulder width collapses in 2-D projection.

Result: coordinates in body-proportional units.  1.0 ≈ one shoulder-width.
        Visibility scores are kept unchanged.  NaN frames stay NaN.

Output NPZ keys:
  keypoints    (N, 33, 4)  [x_norm, y_norm, z_norm, visibility]
  frame_indices (N,)        same as input
  timestamps   (N,)         same as input
  detected     (N,)         same as input
  hip_centers  (N, 2)       translation vector used (for inverse transform)
  scales       (N,)         scale factor used      (for inverse transform)

Usage:
    python src/phase1/normalize_keypoints.py output/jennie-test_keypoints.npz
    python src/phase1/normalize_keypoints.py output/   # batch all *.npz in dir
"""

import argparse
import sys
from pathlib import Path

import numpy as np

# BlazePose landmark indices used for normalization
_L_SHOULDER = 11
_R_SHOULDER = 12
_L_HIP      = 23
_R_HIP      = 24


def normalize_pose(keypoints: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Hip-center translation + adaptive scale normalization.

    Parameters
    ----------
    keypoints : (N, 33, 4)  [x, y, z, visibility]  full-frame normalized

    Returns
    -------
    normalized  : (N, 33, 4)  body-proportional coordinates
    scales      : (N,)        scale factor per frame (NaN on undetected frames)
    hip_centers : (N, 2)      hip midpoint per frame (NaN on undetected frames)
    """
    left_shoulder  = keypoints[:, _L_SHOULDER, :2]   # (N, 2)
    right_shoulder = keypoints[:, _R_SHOULDER, :2]
    left_hip       = keypoints[:, _L_HIP,      :2]
    right_hip      = keypoints[:, _R_HIP,      :2]

    hip_center      = (left_hip + right_hip) / 2.0           # (N, 2)
    shoulder_center = (left_shoulder + right_shoulder) / 2.0 # (N, 2)

    shoulder_width = np.linalg.norm(right_shoulder - left_shoulder, axis=1)  # (N,)
    torso_height   = np.linalg.norm(shoulder_center - hip_center,   axis=1)  # (N,)

    # Adaptive scale: whichever is larger is more reliable in that frame
    scale = np.maximum(shoulder_width, torso_height)  # (N,)

    # Zero / near-zero / NaN → mark as NaN so downstream code can skip
    scale = np.where(np.isfinite(scale) & (scale > 1e-6), scale, np.nan)

    # (N,) → (N, 1, 1) for broadcasting over (N, 33, 2)
    scale3 = scale[:, np.newaxis, np.newaxis]
    hip2   = hip_center[:, np.newaxis, :]       # (N, 1, 2)

    norm_xy = (keypoints[:, :, :2] - hip2) / scale3  # (N, 33, 2)

    hip_z  = (keypoints[:, _L_HIP, 2] + keypoints[:, _R_HIP, 2]) / 2.0  # (N,)
    norm_z = (keypoints[:, :, 2] - hip_z[:, np.newaxis]) / scale[:, np.newaxis]  # (N, 33)

    normalized = np.concatenate([
        norm_xy,                       # (N, 33, 2)
        norm_z[:, :, np.newaxis],      # (N, 33, 1)
        keypoints[:, :, 3:4],          # (N, 33, 1) visibility — unchanged
    ], axis=-1)  # (N, 33, 4)

    return normalized, scale, hip_center


def normalize_file(src: Path, dst: Path) -> dict:
    """Normalize one NPZ file and write the result.  Returns a stats dict."""
    data = np.load(src)
    keypoints = data["keypoints"]          # (N, 33, 4)
    detected  = data["detected"]           # (N,)  bool

    norm_kp, scales, hip_centers = normalize_pose(keypoints)

    n_detected   = int(detected.sum())
    n_normalized = int(np.isfinite(scales).sum())

    np.savez_compressed(
        dst,
        keypoints    = norm_kp.astype(np.float32),
        frame_indices= data["frame_indices"],
        timestamps   = data["timestamps"],
        detected     = detected,
        hip_centers  = hip_centers.astype(np.float32),
        scales       = scales.astype(np.float32),
    )

    return {
        "frames":      keypoints.shape[0],
        "detected":    n_detected,
        "normalized":  n_normalized,
        "skipped":     n_detected - n_normalized,
    }


def _spot_check(dst: Path):
    """Print a quick sanity check on the normalized output."""
    d = np.load(dst)
    kp = d["keypoints"]   # (N, 33, 4)
    sc = d["scales"]

    # Find first frame with a valid scale
    valid = np.where(np.isfinite(sc))[0]
    if len(valid) == 0:
        print("  [!] no valid frames found in output")
        return

    i = valid[0]
    hip_mid   = (kp[i, _L_HIP, :2] + kp[i, _R_HIP, :2]) / 2.0
    l_sh, r_sh = kp[i, _L_SHOULDER, :2], kp[i, _R_SHOULDER, :2]
    sh_width  = float(np.linalg.norm(r_sh - l_sh))

    print(f"  frame {i}: hip_center_norm = [{hip_mid[0]:.4f}, {hip_mid[1]:.4f}]  "
          f"(expect ~0, ~0)")
    print(f"  frame {i}: shoulder_width_norm = {sh_width:.4f}  "
          f"(expect <= 1.0, close to 1.0 when frontal)")


def main():
    parser = argparse.ArgumentParser(
        description="Normalize *_keypoints.npz -> *_keypoints_norm.npz"
    )
    parser.add_argument(
        "input",
        help="Path to a *_keypoints.npz file, or a directory containing them",
    )
    parser.add_argument(
        "--out", default=None,
        help="Output directory (default: same directory as input)",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite existing *_keypoints_norm.npz files",
    )
    args = parser.parse_args()

    src_path = Path(args.input)

    if src_path.is_dir():
        sources = sorted(src_path.glob("*_keypoints.npz"))
        if not sources:
            print(f"No *_keypoints.npz files found in {src_path}")
            sys.exit(1)
    elif src_path.is_file():
        sources = [src_path]
    else:
        print(f"Input not found: {src_path}")
        sys.exit(1)

    out_dir = Path(args.out) if args.out else None

    for src in sources:
        dst_dir  = out_dir if out_dir else src.parent
        dst_name = src.name.replace("_keypoints.npz", "_keypoints_norm.npz")
        dst      = dst_dir / dst_name

        if dst.exists() and not args.overwrite:
            print(f"  skip (exists) {dst.name}  — use --overwrite to replace")
            continue

        print(f"Normalizing {src.name} -> {dst.name}")
        stats = normalize_file(src, dst)
        print(f"  {stats['frames']} frames | "
              f"{stats['detected']} detected | "
              f"{stats['normalized']} normalized | "
              f"{stats['skipped']} skipped (degenerate scale)")
        _spot_check(dst)


if __name__ == "__main__":
    main()
