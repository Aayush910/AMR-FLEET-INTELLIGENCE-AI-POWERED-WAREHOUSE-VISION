# AMR Fleet Intelligence & AI-Powered Warehouse Vision

A Python-based **Distributed Smart Warehouse Management & Computer Vision Obstacle-Perception System** combining a real-time multi-AMR (Autonomous Mobile Robot) simulation with deep-learning object and obstacle detection.

---

## Overview

Modern warehouses require both **scalable fleet coordination** and **automated visual monitoring**. This project implements two modular subsystems:

1. **Distributed AMR Fleet Simulation & Coordination (`simulation/`, `coordination/`):**
   * Real-time **28×20 warehouse grid** in Pygame (`1400×850` dashboard at 60 FPS) with 4 operational zones (`ZONE A`–`ZONE D`), 12 static storage racks, and 3 stations (`PICKUP`, `DELIVERY`, `CHARGING`).
   * **5 heterogeneous AMRs** (`AMR-01`–`AMR-05`) with live battery tracking, movement trails, and stuck-progress monitoring.
   * **Manhattan-heuristic A\* Path Planning** (`AStarPlanner`) with optional reserved-cell congestion penalties.
   * **Decentralized Task Allocation** (`DistributedCoordinator`) using composite cost bidding (travel time, battery penalty, workload) and **Gale–Shapley-style** stable matching over a simulated P2P `CommunicationNetwork`.
   * **Traffic Negotiation & Deadlock Recovery** (`TrafficNegotiator`) featuring continuous closest-approach collision prediction (`min_distance = 0.82` cells), fail-safe halting on packet loss, wait-time priority arbitration, cascading safety validation, and automatic dynamic-obstacle A\* detour recovery (`3.0` s deadlock threshold, `2.0` s cooldown).

2. **Computer Vision & Obstacle Perception (`computer_vision/`):**
   * **Live Zero-Shot Detection:** `WarehouseObjectDetector` powered by Ultralytics `YOLOWorld` (`yolov8s-worldv2.pt`) across 20 warehouse/environment classes.
   * **Safety Obstacle Filtering:** `ObstacleMapper` filters 10 dynamic hazard classes (`person`, `chair`, `suitcase`, `backpack`, etc., `conf >= 0.15`) and exports structured JSON to `experiments/detections/latest_obstacles.json`.
   * **Custom 25-Class YOLO11n Pipeline:** Dataset acquisition (`dataset_collector.py`), Hugging Face `Mact0/warehouse-object-detection` export (`load_hf_dataset.py`), Omniverse `.npy`/`.json` to YOLO conversion (`convert_dataset.py`), integrity validation (`validate_dataset.py`), and `YOLO11n` training/evaluation (`train_custom_model.py`).

---

## Project Structure

```text
Smart-Warehouse-main/
├── main.py                                 # Entry point launching the AMR fleet simulation
├── requirements.txt                        # Python dependencies
├── simulation/
│   ├── warehouse.py                        # Pygame UI, 28x20 map, zones, racks, 3-phase update loop
│   └── robot.py                            # Robot kinematics, battery drain, trails, stuck monitor
├── coordination/
│   ├── path_planning.py                    # AStarPlanner (4-way grid search, Manhattan heuristic)
│   ├── distributed_coordinator.py          # CommunicationNetwork, RobotAgent bidding, Gale-Shapley
│   └── traffic_negotiator.py               # Closest-approach prediction, priority & deadlock recovery
├── computer_vision/
│   ├── warehouse_vision.py                 # Live camera pipeline (detection + obstacle mapping)
│   ├── object_detection.py                 # YOLOWorld zero-shot detector (20 classes)
│   ├── obstacle_mapper.py                  # Safety obstacle filter -> latest_obstacles.json
│   ├── train_custom_model.py               # Custom YOLO11n training & val/test evaluation
│   ├── test_custom_model.py                # Single-image inference test with trained weights
│   ├── test_obstacle_mapper.py             # Smoke test for ObstacleMapper
│   ├── dataset_collector.py                # OpenCV webcam image capture tool
│   ├── load_hf_dataset.py                  # Hugging Face Mact0/warehouse-object-detection exporter
│   ├── convert_dataset.py                  # Raw .npy/.json to YOLO .txt converter
│   ├── validate_dataset.py                 # YOLO dataset parity and coordinate validator
│   ├── inspect_dataset.py                  # Dataset directory structure inspector
│   └── inspect_annotations.py              # Raw JSON/NPY annotation inspector
└── datasets/                               # Cached Hugging Face & custom webcam raw images
```

---

## Tech Stack

* **Simulation & UI:** Python, Pygame (`2.6.1`)
* **Deep Learning & Computer Vision:** PyTorch (`2.15.0`), Ultralytics (`YOLO11`, `YOLOWorld`), OpenCV (`5.0.0.93`)
* **Data & Tooling:** Hugging Face `datasets`, NumPy, PyYAML, Pillow

---

## Installation & Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the AMR Fleet Simulation
```bash
python main.py
```
* **Controls:** `G` toggles the grid overlay, `Z` toggles zone shading, `ESC` exits.
* **Console Output:** Displays task bidding assignments, `[COORDINATION]` logs, P2P message counts, and a `TRAFFIC REPORT` every 2 seconds.

### 3. Run Live Computer Vision Obstacle Detection
```bash
python -m computer_vision.warehouse_vision
```
* Captures frames from your default webcam (`camera_index=0`), runs `YOLOWorld`, displays bounding boxes and counts, and writes filtered hazards to `experiments/detections/latest_obstacles.json`. Press `Q` to quit.

### 4. Prepare Dataset & Train Custom YOLO11n
```bash
# Option A: Download & export Hugging Face warehouse dataset (25 classes)
python -m computer_vision.load_hf_dataset

# Option B: Convert local raw Omniverse annotations to YOLO format
python -m computer_vision.convert_dataset

# Train & evaluate YOLO11n (50 epochs, 640x640, batch 8)
python -m computer_vision.train_custom_model
```

---

## Evaluation Highlights

* **Fleet Coordination (60 s / 3,600-frame headless benchmark):**
  * `100` P2P messages for initial 5×5 Gale–Shapley task allocation.
  * `26/26` (`100%`) deadlock recoveries and zero collisions across `0%`–`30%` simulated packet loss.
* **Custom `YOLO11n` (80 unseen test images across 25 warehouse classes):**
  * **Precision:** `70.40%` | **Recall:** `53.14%` | **mAP50:** `52.28%` | **mAP50-95:** `36.33%`

---

## Team

* **Aayush Verma**
* **Akshat Arora**
* **Deepak**
