<div align="center">

# 🎯 YOLO Custom Object Detection

**Train your own real-time object detector from scratch — webcam capture → label → train → deploy**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![YOLO](https://img.shields.io/badge/YOLO-11n%20%7C%20v5-00CCFF?logo=ultralytics)
![PyTorch](https://img.shields.io/badge/PyTorch-2.12-EE4C2C?logo=pytorch)
![OpenCV](https://img.shields.io/badge/OpenCV-4.13-5C3EE8?logo=opencv)
![License](https://img.shields.io/badge/License-MIT-green)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github)

[Key Features](#-key-features) •
[Demo](#-demo) •
[Quick Start](#-quick-start) •
[Results](#-results) •
[Roadmap](#-roadmap) •
[Contributing](#-contributing)

---

https://github.com/user-attachments/assets/your-demo-gif

</div>

## 🔍 What Is This?

A **complete end-to-end pipeline** for training a custom YOLO object detection model on **your own objects**. No prior ML experience needed. The notebook guides you through:

1. 📸 **Capturing images** via webcam
2. 🏷️ **Labeling** with LabelImg (YOLO format)
3. 📊 **Splitting** train/validation sets
4. 🚀 **Training** YOLO on your custom dataset
5. 🎯 **Evaluating** with precision, recall, mAP metrics
6. 📷 **Live detection** through webcam

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| **Zero-to-Deploy Pipeline** | One notebook — capture to inference |
| **Custom Categories** | Detect ANY 4+ objects you choose |
| **No GPU Required** | Trains on CPU (GPU optional) |
| **YOLO11n / YOLOv5** | State-of-the-art real-time detection |
| **Pre-trained Weights** | Transfer learning from YOLO11n.pt |
| **Live Webcam Detection** | Real-time inference on webcam feed |
| **Interactive Labeling** | LabelImg integration for annotation |
| **Rich Visualizations** | Confusion matrix, PR curves, batch predictions |

## 🎯 Results (50 Epochs, CPU)

| Metric | Value |
|--------|-------|
| **mAP50** | **0.995** |
| **mAP50-95** | **0.918** |
| **Precision** | **0.984** |
| **Recall** | **0.986** |
| **Classes** | cup, phone, remote, face cap |
| **Dataset Size** | ~120 images (30 per class) |
| **Image Size** | 320×320 |
| **Training Time** | ~29 min (CPU, Core i5) |

<img src="runs/detect/quick_test-2/results.png" alt="Training Results" width="600"/>
<img src="runs/detect/quick_test-2/confusion_matrix.png" alt="Confusion Matrix" width="400"/>

## 🧰 Requirements

- Python 3.10+
- OpenCV (`cv2`)
- PyTorch 2.x
- Ultralytics YOLO
- LabelImg (for annotation)
- Webcam (built-in or USB)

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/your-username/yolo-custom-object-detection.git
cd yolo-custom-object-detection

# 2. Set up virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/macOS

# 3. Install dependencies
pip install ultralytics opencv-python labelimg matplotlib pyyaml

# 4. Launch the notebook
jupyter notebook yolo_object_detection.ipynb
```

## 📖 Usage Guide

### Step 1 — Configure Your Categories

Edit the `LABELS` list in the notebook to your 4 custom objects:

```python
LABELS = ['cup', 'phone', 'remote', 'face cap']  # ← Change these
```

### Step 2 — Capture Images

The webcam capture script takes `NUMBER_IMGS` (default: 30) photos per category with a delay between shots. Swap objects during the 5-second pause between categories.

> 💡 **Tip:** Capture from different angles, lighting conditions, and backgrounds for best results.

### Step 3 — Label with LabelImg

Launch LabelImg, set it to **YOLO format**, open each category folder, and draw bounding boxes:

```python
labelImg              # Launch the annotation tool
# Open Dir → data/images/<category>
# Save Dir → data/labels/<category>
# Press W → draw box → type class name → Enter → D (next image)
```

### Step 4 — Train

```bash
yolo train data=data.yaml model=yolo11n.pt epochs=100 imgsz=320
```

### Step 5 — Run Live Detection

```python
yolo predict model=runs/detect/train/weights/best.pt source=0 show=True
```

## 📂 Project Structure

```
yolo-custom-object-detection/
├── yolo_object_detection.ipynb   # Main notebook (capture → train → detect)
├── data.yaml                      # Dataset configuration
├── dataset.yaml                   # Alternative dataset config
├── data/
│   ├── images/
│   │   ├── train/                 # Training images
│   │   └── val/                   # Validation images
│   └── labels/
│       ├── train/                 # Training labels (YOLO .txt)
│       └── val/                   # Validation labels (YOLO .txt)
├── runs/detect/
│   ├── quick_test-2/              # Trained model outputs
│   │   ├── weights/
│   │   │   ├── best.pt            # Best model weights
│   │   │   └── last.pt            # Last epoch weights
│   │   ├── results.png            # Training curves
│   │   ├── confusion_matrix.png   # Confusion matrix
│   │   └── *.jpg                  # Prediction visualizations
│   └── my_detector/               # Another trained variant
├── yolo11n.pt                     # Pre-trained YOLO11n weights
├── yolov5/                        # YOLOv5 repo (optional)
└── README.md
```

## 📊 Dataset Format

Labels follow the **YOLO format**:

```
<class_id> <x_center> <y_center> <width> <height>
```

Example (`cup.005acbc0.txt`):
```
0 0.5 0.5 0.3 0.4
```

Where coordinates are **normalized** (0–1) relative to image dimensions.

## 🧪 Advanced Usage

### Hyperparameter Tuning

```python
yolo train data=data.yaml model=yolo11n.pt epochs=200 imgsz=640 batch=8 lr0=0.005
```

### Export to ONNX / TensorRT

```python
yolo export model=runs/detect/quick_test-2/weights/best.pt format=onnx
```

### Detection on Images / Video

```python
yolo predict model=best.pt source=video.mp4 show=True save=True
```

## 🗺️ Roadmap

- [ ] Multi-class support beyond 4 objects
- [ ] TensorRT / ONNX deployment
- [ ] Mobile (Android/iOS) integration
- [ ] Automated hyperparameter search
- [ ] Web dashboard for labeling review
- [ ] Active learning for hard examples
- [ ] Hugging Face model hosting

## 🤝 Contributing

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 🧑‍💻 Author

**Tabe Joel**

[![GitHub](https://img.shields.io/badge/GitHub-@username-181717?logo=github)](https://github.com/Joeltabe)
[![Twitter](https://img.shields.io/badge/Twitter-@handle-1DA1F2?logo=twitter)](https://x.com/MrRobot8891)

## 📄 License

Distributed under the **MIT License**. See [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) — State-of-the-art detection
- [LabelImg](https://github.com/tzutalin/labelImg) — Image annotation tool
- [PyTorch](https://pytorch.org/) — Deep learning framework

---

<div align="center">
⭐ **Star this repo** if you found it useful! <br>
🐛 Found a bug? [Open an issue](https://github.com/your-username/yolo-custom-object-detection/issues)
</div>
