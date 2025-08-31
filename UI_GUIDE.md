# Pedestrian Detection System - Web UI Guide

## 🚀 Quick Start

### For Windows Users:
```bash
# Double-click or run:
run_ui.bat

# Or manually:
python run_ui.py
```

### For Unix/Linux/Mac Users:
```bash
# Make executable and run:
chmod +x run_ui.sh
./run_ui.sh

# Or manually:
python3 run_ui.py
```

### Demo Setup (First Time):
```bash
python demo_setup.py
python run_ui.py
```

## 🌐 Accessing the UI

Once launched, the web interface will automatically open in your default browser at:
- **URL**: `http://localhost:8501`
- **Port**: 8501 (configurable)

## 📱 Interface Overview

The UI is organized into 5 main tabs:

### 🔍 Detection Tab
**Purpose**: Upload images and run pedestrian detection

**Features**:
- **File Upload**: Drag & drop or browse for images
- **Supported Formats**: PNG, JPG, JPEG, BMP, TIFF
- **Model Selection**: Choose which models to run
- **Real-time Results**: View detections with bounding boxes
- **Performance Metrics**: Inference time and confidence scores

**How to Use**:
1. Upload an image using the file uploader
2. Select which models to run (HOG+SVM, CNN, YOLO)
3. Click "Run Detection"
4. View results side-by-side for comparison

### 📊 Analysis Tab
**Purpose**: View performance analysis and comparisons

**Features**:
- **Model Comparison**: Interactive charts comparing all models
- **Performance Metrics**: Accuracy, Precision, Recall, F1-Score
- **Confusion Matrices**: Visual representation of model performance
- **Detailed Tables**: Comprehensive metrics breakdown

**How to Use**:
1. Navigate to the Analysis tab
2. View the comparison charts
3. Examine confusion matrices
4. Review detailed performance tables

### 📈 Training Tab
**Purpose**: Monitor training progress and manage models

**Features**:
- **Training History**: Loss and accuracy plots
- **Model Controls**: Retrain models and generate reports
- **Progress Monitoring**: Real-time training updates

**How to Use**:
1. View training history plots
2. Use training controls to retrain models
3. Generate new performance reports

### ℹ️ System Info Tab
**Purpose**: Check system requirements and compatibility

**Features**:
- **Hardware Info**: CPU, RAM, GPU details
- **Software Versions**: Python, OpenCV, and other dependencies
- **System Compatibility**: Check if your system meets requirements

### 📚 About Tab
**Purpose**: Learn about the project and algorithms

**Features**:
- **Project Overview**: Complete project documentation
- **Algorithm Explanations**: How each method works
- **Technical Details**: Implementation specifics
- **Usage Instructions**: How to use the system

## 🎯 Model Information

### HOG + SVM (Histogram of Oriented Gradients + Support Vector Machine)
- **Type**: Traditional Computer Vision
- **Strengths**: Fast, lightweight, good for real-time
- **Use Case**: When speed is more important than accuracy
- **Best For**: Simple scenes, limited computational resources

### CNN (Convolutional Neural Network)
- **Type**: Deep Learning
- **Strengths**: High accuracy, automatic feature learning
- **Use Case**: When accuracy is paramount
- **Best For**: Complex scenes, sufficient training data

### YOLO (You Only Look Once)
- **Type**: Real-time Object Detection
- **Strengths**: Excellent speed-accuracy balance
- **Use Case**: Real-time applications
- **Best For**: Video processing, live detection

## ⚙️ Configuration

The UI can be configured using `ui_config.json`:

```json
{
    "ui_settings": {
        "page_title": "Pedestrian Detection System",
        "layout": "wide"
    },
    "detection_settings": {
        "confidence_threshold": 0.5,
        "max_file_size": 10
    }
}
```

## 🔧 Troubleshooting

### Common Issues:

**1. UI won't start**
```bash
# Check Python installation
python --version

# Install dependencies
pip install -r requirements.txt

# Check if Streamlit is installed
pip install streamlit
```

**2. Models not loading**
```bash
# Run demo setup to create models
python demo_setup.py

# Or run full training
python main.py
```

**3. Browser doesn't open automatically**
- Manually navigate to `http://localhost:8501`
- Check if port 8501 is available

**4. Slow performance**
- Reduce image size before uploading
- Use fewer models simultaneously
- Check system resources

### Error Messages:

**"No models available"**
- Run `python demo_setup.py` to create demo models
- Or run `python main.py` for full training

**"Dependencies missing"**
- Run `pip install -r requirements.txt`
- Check Python version (3.8+ required)

**"Port already in use"**
- Stop other Streamlit applications
- Change port in `run_ui.py`

## 📊 Understanding Results

### Detection Results:
- **Bounding Boxes**: Green for pedestrians, red for non-pedestrians
- **Confidence Score**: Probability of correct detection (0-1)
- **Inference Time**: How long the model took to process

### Performance Metrics:
- **Accuracy**: Overall correctness percentage
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall

### Confusion Matrix:
- **True Positives**: Correctly identified pedestrians
- **False Positives**: Non-pedestrians identified as pedestrians
- **True Negatives**: Correctly identified non-pedestrians
- **False Negatives**: Pedestrians missed by the model

## 🚀 Advanced Usage

### Custom Model Integration:
1. Place your model files in `data/models/`
2. Update `ui_config.json` with model information
3. Restart the UI

### Batch Processing:
- Use the main script for batch processing: `python main.py`
- Results will be available in the UI

### Custom Datasets:
1. Place images in `data/raw/pos/` and `data/raw/neg/`
2. Run preprocessing: `python src/data_preprocessing.py`
3. Retrain models through the UI or main script

## 📞 Support

For issues or questions:
1. Check this guide first
2. Review the main README.md
3. Check the project documentation
4. Examine error messages in the terminal

## 🔄 Updates

To update the UI:
1. Pull latest changes from repository
2. Update dependencies: `pip install -r requirements.txt`
3. Restart the UI

---

**Happy Detecting! 🚶‍♂️🚶‍♀️**
