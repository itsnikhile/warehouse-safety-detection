# 👁️ Real-Time Warehouse Safety Detection (YOLOv8)

> Detecting unsafe worker-forklift proximity on a factory floor in real time — 60+ FPS on edge hardware.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange?style=flat-square)
![TensorRT](https://img.shields.io/badge/TensorRT-FP16-76B900?style=flat-square&logo=nvidia)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?style=flat-square&logo=docker)

---

## 🎯 The Problem

A warehouse had recurring near-miss incidents between forklifts and workers. CCTV existed but required constant manual monitoring — impossible at scale. Goal: automatically flag dangerous proximity events in real time.

---

## 🏗️ Architecture

```
CCTV Cameras (RTSP streams)
        │
        ▼
YOLOv8m (TensorRT FP16 — 9ms/frame)
        │
   ┌────┴────┐
   ▼         ▼
Proximity  Zone Violation
 Check      Check
   │         │
   └────┬────┘
        ▼
  WebSocket Alert → Control Room Dashboard
```

---

## 📊 Results

| Metric | Value |
|---|---|
| mAP@0.5 | **91%** |
| Inference Latency | **9ms** (TensorRT FP16) |
| Near-miss Reduction | **40%** in 3 months |
| Streams Processed | 4 simultaneous cameras |

---

## 🗄️ Dataset

- **8,000 annotated frames** from real warehouse CCTV
- **5 classes:** worker, forklift, hard-hat, safety-vest, danger-zone
- Annotated with Roboflow, augmented with mosaic + HSV shifts
- Class imbalance handled with focal loss + forklift oversampling

---

## ⚡ Key Challenges Solved

| Challenge | Solution |
|---|---|
| Lighting variation | CLAHE pre-processing + HSV augmentation |
| Distance estimation | Pixel-per-metre calibration per camera |
| Edge memory limits | TensorRT INT8 quantization, pinned memory |

---

## 🚀 Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Train on your dataset (place data in dataset/ folder)
python train.py

# Run on webcam (or replace 0 with RTSP URL)
python detect.py
```

---

## 🛠️ Tech Stack
`Python` `YOLOv8` `OpenCV` `TensorRT` `FastAPI` `Docker` `NVIDIA Jetson`

---

*Built by Nikhil E*
