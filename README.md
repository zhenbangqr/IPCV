# Pedestrian Detection Project

## Project Overview
This project implements and compares multiple algorithms for pedestrian detection:
1. **Traditional Machine Learning**: Histogram of Oriented Gradients (HOG) + Support Vector Machine (SVM)
2. **Convolutional Neural Network (CNN)**: Custom CNN architecture
3. **YOLO (You Only Look Once)**: YOLOv5 implementation

## Problem Statement
Pedestrian detection is a critical computer vision task with applications in:
- Autonomous vehicles
- Surveillance systems
- Traffic monitoring
- Security systems

## Background Study
### State-of-the-Art Methods:
- **HOG + SVM**: Traditional approach using hand-crafted features
- **CNN**: Deep learning approach with automatic feature extraction
- **YOLO**: Real-time object detection with high accuracy

## Dataset
We use the **INRIA Person Dataset** which contains:
- Positive samples: 2,416 pedestrian images
- Negative samples: 1,218 non-pedestrian images
- Test set: 1,132 images

## Project Structure
```
pedestrian_detection/
├── data/
│   ├── raw/
│   ├── processed/
│   └── models/
├── src/
│   ├── data_preprocessing.py
│   ├── hog_svm.py
│   ├── cnn_model.py
│   ├── yolo_detection.py
│   ├── evaluation.py
│   ├── utils.py
│   └── ui_app.py              # Streamlit web interface
├── notebooks/
│   ├── data_exploration.ipynb
│   └── model_comparison.ipynb
├── reports/                   # Generated reports and visualizations
├── requirements.txt
├── main.py                    # Main orchestration script
├── run_ui.py                  # UI launcher
└── demo_setup.py              # Demo setup script
```

## Web Interface

The project includes a modern web-based user interface built with Streamlit that provides:

### 🔍 Detection Tab
- Upload images for pedestrian detection
- Run detection with multiple models simultaneously
- View results with bounding boxes and confidence scores
- Compare inference times across models

### 📊 Analysis Tab
- Interactive model performance comparison charts
- Confusion matrices visualization
- Detailed metrics tables
- Performance analysis reports

### 📈 Training Tab
- Training history visualization
- Model training controls
- Progress monitoring
- Report generation

### ℹ️ System Info Tab
- Hardware and software requirements
- System compatibility check
- Performance benchmarks

### 📚 About Tab
- Project documentation
- Algorithm explanations
- Technical details
- Usage instructions

## Setup Instructions
1. Create virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. **Quick Start (Recommended)**:
   ```bash
   # For demo with UI
   python demo_setup.py
   python run_ui.py
   
   # For full system
   python main.py
   ```

4. **Manual Setup** (if needed):
   ```bash
   # Download dataset
   python src/download_dataset.py
   
   # Run preprocessing
   python src/data_preprocessing.py
   
   # Train and evaluate models
   python main.py
   ```

5. **Launch Web UI**:
   ```bash
   python run_ui.py
   ```

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-Score
- Mean Average Precision (mAP)
- Inference Time

## Results Comparison
The project compares the performance of different algorithms in terms of:
- Detection accuracy
- Processing speed
- Resource requirements
- Real-world applicability
