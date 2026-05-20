# Dance Pose Labeling Model — Project Tracker

**Started:** May 2026  
**Goal:** Build a dance pose classification model from video input, integrated into an app. Showcase in job interviews.

---

## Project Overview

A two-stage pipeline:
1. **Pose Estimation** — extract skeletal keypoints per frame (MediaPipe Pose)
2. **Pose Classification** — classify sequences of keypoints into labeled dance moves (LSTM → upgrade to GCN/Transformer)

**Target stack:** MediaPipe + Python (training) → TensorFlow.js or TFLite (app deployment)

---

## Phase 1 — Pose Extraction Pipeline (Weeks 1–2)

**Goal:** Get MediaPipe running on video input and visualize keypoints.

- [ ] Set up Python environment (MediaPipe, OpenCV, NumPy, TensorFlow/PyTorch)
- [ ] Run MediaPipe Pose on a sample video and visualize 33 landmarks
- [ ] Write a pipeline to extract keypoints from a full video and save to CSV/NPZ
- [ ] Normalize keypoints (relative to hip center + shoulder width)
- [ ] Explore an existing dataset (AIST++, UCF-101 dance subset, or Let's Dance)

**Notes:**  

---

## Phase 2 — Baseline Classifier (Weeks 2–3)

**Goal:** Train a working LSTM classifier on keypoint sequences.

- [ ] Prepare training data (sliding window: ~30–60 frames, stride 10)
- [ ] Handle class imbalance (weighted loss or oversampling)
- [ ] Build and train LSTM model
- [ ] Evaluate: per-frame accuracy + segment-level accuracy
- [ ] Plot confusion matrix — identify which poses are being confused

**Baseline results:**  
| Metric | Score |
|--------|-------|
| Per-frame accuracy | |
| Segment accuracy | |
| # Classes | |
| # Training samples | |

**Notes:**  

---

## Phase 3 — Model Upgrade (Weeks 3–4)

**Goal:** Improve performance with a better architecture and document the trade-offs.

- [ ] Implement Transformer or GCN (ST-GCN) classifier
- [ ] Run ablation study (LSTM vs Transformer vs GCN)
- [ ] Experiment with data augmentation (flip, rotate, scale, noise)
- [ ] Benchmark inference latency vs accuracy
- [ ] Choose final architecture and justify the decision

**Ablation Results:**  
| Architecture | Accuracy | Latency | Notes |
|---|---|---|---|
| LSTM | | | |
| Transformer | | | |
| ST-GCN | | | |

**Notes:**  

---

## Phase 4 — App Integration (Weeks 4–6)

**Goal:** Build a working app with real-time pose labeling.

- [ ] Choose platform: Web (TensorFlow.js) / Mobile (TFLite) / Desktop
- [ ] Export trained model to target format
- [ ] Integrate MediaPipe into app for live camera feed
- [ ] Run classifier on rolling frame buffer (real-time inference)
- [ ] Display predicted pose label overlaid on video
- [ ] Polish UI for demo purposes

**Notes:**  

---

## Phase 5 — Write-Up & Interview Prep (Week 6)

**Goal:** Document the project clearly for interviews and portfolio.

- [ ] Write project README (problem, approach, results, demo)
- [ ] Push code to GitHub with clear structure and comments
- [ ] Record a short demo video (live pose labeling in the app)
- [ ] Prepare talking points: architecture choices, trade-offs, what you'd do differently
- [ ] Add to resume / portfolio

**Interview talking points to prepare:**
- Why two-stage pipeline vs. end-to-end?
- Why GCN/Transformer over LSTM? (or vice versa — justify your final choice)
- How did you handle data scarcity?
- Latency vs. accuracy trade-off decision
- What would you improve with more time/data?

**Notes:**  

---

## Datasets & Resources

| Resource | Link | Notes |
|---|---|---|
| MediaPipe Pose | https://developers.google.com/mediapipe/solutions/vision/pose_landmarker | |
| AIST++ Dataset | https://google.github.io/aistplusplus_dataset/ | |
| Let's Dance Dataset | https://www.cc.gatech.edu/cpl/projects/dance/ | |
| UCF-101 | https://www.crcv.ucf.edu/data/UCF101.php | |
| ST-GCN paper | https://arxiv.org/abs/1801.07455 | Skeleton-based action recognition |
| NTU RGB+D | https://rose1.ntu.edu.sg/dataset/actionRecognition/ | General action recognition |

---

## Decisions Log

*Record key decisions and why you made them.*

| Date | Decision | Reasoning |
|---|---|---|
| | | |

---

## Blockers & Open Questions

- 

---

*Last updated: May 2026*
