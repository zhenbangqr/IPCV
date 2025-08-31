# 🎯 YOLO-Style CNN Multiple Pedestrian Detection Guide

## 📋 **Overview**

The YOLO-Style CNN is a state-of-the-art approach for multiple pedestrian detection that combines the efficiency of YOLO architecture with the power of CNN backbones. This implementation provides **native multiple object detection** without the need for sliding windows.

## 🚀 **Key Features**

### ✅ **Advantages**
- **🎯 Native Multiple Detection**: Detects multiple pedestrians in a single pass
- **⚡ Fast Inference**: No sliding window needed - much faster than traditional approaches
- **📍 Precise Bounding Boxes**: Accurate localization of each pedestrian
- **🏗️ EfficientNet-B2 Backbone**: Powerful feature extraction
- **🎨 Advanced Augmentation**: Comprehensive data augmentation pipeline
- **🔄 Real-time Ready**: Optimized for real-time applications

### 🔧 **Technical Specifications**
- **Architecture**: YOLO-style grid-based detection with EfficientNet-B2 backbone
- **Input Size**: 224x224 pixels
- **Grid Size**: 7x7 (configurable)
- **Output**: Bounding boxes with confidence scores
- **Loss Function**: Custom YOLO-style loss with coordinate, confidence, and classification components

## 📁 **Project Structure**

```
IPCV/
├── src/
│   ├── yolo_style_cnn.py          # Main YOLO-Style CNN implementation
│   └── ui_app.py                  # Updated UI with YOLO-Style CNN integration
├── train_yolo_style_cnn.py        # Training script
├── data/
│   ├── images/                    # Training images
│   └── annotations.json           # Bounding box annotations
├── models/
│   └── yolo_style_cnn_pedestrian.pth  # Trained model
└── YOLO_STYLE_CNN_GUIDE.md        # This guide
```

## 🎯 **How It Works**

### **1. Grid-Based Detection**
```
Input Image (224x224) → EfficientNet-B2 → 7x7 Grid → Detection Head → Bounding Boxes
```

### **2. YOLO-Style Architecture**
- **Grid Division**: Image divided into 7x7 grid cells
- **Per-Cell Prediction**: Each cell predicts:
  - Bounding box coordinates (x, y, w, h)
  - Confidence score
  - Class probabilities
- **Non-Maximum Suppression**: Removes overlapping detections

### **3. Training Process**
- **Data Preparation**: Images with bounding box annotations
- **Grid Target Creation**: Convert annotations to grid format
- **Loss Calculation**: Combined coordinate, confidence, and classification loss
- **Optimization**: AdamW optimizer with cosine annealing scheduler

## 🛠️ **Setup and Installation**

### **1. Prerequisites**
```bash
# Ensure you have the required packages
pip install torch torchvision albumentations opencv-python numpy pillow
```

### **2. Data Preparation**
Create your dataset with the following structure:

**Annotations Format** (`data/annotations.json`):
```json
{
  "image1.jpg": [[100, 50, 180, 250, 1], [300, 60, 380, 240, 1]],
  "image2.jpg": [[150, 100, 220, 260, 1]],
  "image3.jpg": [],
  "image4.jpg": [[80, 80, 160, 200, 1], [200, 90, 280, 210, 1], [320, 70, 400, 190, 1]]
}
```

**Image Structure**:
```
data/
├── images/
│   ├── image1.jpg
│   ├── image2.jpg
│   ├── image3.jpg
│   └── image4.jpg
└── annotations.json
```

### **3. Training the Model**

#### **Option A: Using the Training Script**
```bash
python train_yolo_style_cnn.py
```

#### **Option B: Using the UI**
1. Start the Streamlit UI: `streamlit run src/ui_app.py`
2. Go to the **📈 Training** tab
3. Click **🎯 Train YOLO-Style CNN**
4. Configure parameters and start training

### **4. Training Parameters**

| Parameter | Default | Range | Description |
|-----------|---------|-------|-------------|
| **Epochs** | 50 | 10-100 | Number of training epochs |
| **Batch Size** | 8 | 4-32 | Training batch size |
| **Learning Rate** | 0.001 | 1e-4 to 3e-3 | Learning rate for optimization |
| **Grid Size** | 7 | 7, 14, 28 | Grid division size |
| **Coordinate Loss Weight** | 5.0 | 1.0-10.0 | Weight for bounding box coordinates |
| **No-Object Loss Weight** | 0.5 | 0.1-1.0 | Weight for background cells |

## 🎮 **Using the Model**

### **1. Detection via UI**
1. Start the Streamlit UI: `streamlit run src/ui_app.py`
2. Go to the **🔍 Detection** tab
3. Upload an image
4. Select **yolo_style_cnn** from the model list
5. Click **🚀 Run Detection**

### **2. Programmatic Usage**
```python
from src.yolo_style_cnn import YOLOStyleDetector

# Load the trained model
detector = YOLOStyleDetector(model_path="models/yolo_style_cnn_pedestrian.pth")

# Detect pedestrians in an image
import cv2
image = cv2.imread("test_image.jpg")
detections = detector.detect_pedestrians(
    image,
    confidence_threshold=0.5,
    iou_threshold=0.3
)

# Process results
for detection in detections:
    bbox = detection['bbox']  # (x1, y1, x2, y2)
    confidence = detection['confidence']
    print(f"Pedestrian detected at {bbox} with confidence {confidence:.3f}")
```

## 📊 **Performance Metrics**

### **Expected Performance**
- **Accuracy**: 85-95% (depending on dataset quality)
- **Inference Speed**: 30-50 FPS on GPU
- **Memory Usage**: ~2GB GPU memory
- **Detection Range**: Multiple pedestrians per image

### **Comparison with Other Methods**

| Method | Multiple Detection | Speed | Accuracy | Complexity |
|--------|-------------------|-------|----------|------------|
| **YOLO-Style CNN** | ✅ Native | ⚡ Fast | 🎯 High | 🏗️ Medium |
| **Sliding Window** | ⚠️ Post-process | 🐌 Slow | 🎯 High | 🏗️ High |
| **Traditional CNN** | ❌ Single | ⚡ Fast | ⚠️ Medium | 🏗️ Low |

## 🔧 **Customization**

### **1. Changing the Backbone**
```python
# In yolo_style_cnn.py, modify the YOLOStyleCNN class
class YOLOStyleCNN(nn.Module):
    def __init__(self, num_classes=1, backbone='efficientnet_b2', grid_size=7):
        # Change backbone here
        if backbone == 'efficientnet_b0':
            from torchvision.models import efficientnet_b0
            self.backbone = efficientnet_b0(weights='IMAGENET1K_V1')
        elif backbone == 'resnet50':
            from torchvision.models import resnet50
            self.backbone = resnet50(weights='IMAGENET1K_V1')
```

### **2. Adjusting Grid Size**
```python
# For higher resolution detection
detector = YOLOStyleDetector()
detector.model.grid_size = 14  # 14x14 grid for finer detection
```

### **3. Custom Loss Weights**
```python
# In the training script
criterion = YOLOStyleLoss(
    lambda_coord=10.0,  # Higher weight for coordinates
    lambda_noobj=0.3    # Lower weight for background
)
```

## 🐛 **Troubleshooting**

### **Common Issues**

#### **1. "Model not found" Error**
```bash
# Solution: Train the model first
python train_yolo_style_cnn.py
```

#### **2. CUDA Out of Memory**
```python
# Solution: Reduce batch size
batch_size = 4  # Instead of 8 or 16
```

#### **3. Poor Detection Results**
```python
# Solutions:
# 1. Increase training epochs
# 2. Improve dataset quality
# 3. Adjust confidence threshold
detections = detector.detect_pedestrians(
    image,
    confidence_threshold=0.3,  # Lower threshold
    iou_threshold=0.5          # Higher NMS threshold
)
```

#### **4. Slow Training**
```python
# Solutions:
# 1. Use GPU acceleration
# 2. Reduce image resolution
# 3. Use smaller batch size
# 4. Enable mixed precision training
```

## 📈 **Advanced Usage**

### **1. Real-time Video Detection**
```python
import cv2
from src.yolo_style_cnn import YOLOStyleDetector

detector = YOLOStyleDetector(model_path="models/yolo_style_cnn_pedestrian.pth")
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Detect pedestrians
    detections = detector.detect_pedestrians(frame)
    
    # Draw results
    for detection in detections:
        bbox = detection['bbox']
        confidence = detection['confidence']
        cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
        cv2.putText(frame, f"{confidence:.2f}", (bbox[0], bbox[1]-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    cv2.imshow('Pedestrian Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

### **2. Batch Processing**
```python
import os
from src.yolo_style_cnn import YOLOStyleDetector

detector = YOLOStyleDetector(model_path="models/yolo_style_cnn_pedestrian.pth")

# Process multiple images
image_dir = "test_images/"
results = {}

for filename in os.listdir(image_dir):
    if filename.endswith(('.jpg', '.png', '.jpeg')):
        image_path = os.path.join(image_dir, filename)
        image = cv2.imread(image_path)
        
        detections = detector.detect_pedestrians(image)
        results[filename] = {
            'detections': len(detections),
            'confidence_scores': [d['confidence'] for d in detections]
        }

print("Batch processing results:", results)
```

## 🎯 **Best Practices**

### **1. Data Quality**
- **High-quality images**: Clear, well-lit images work best
- **Diverse dataset**: Include various lighting conditions, angles, and backgrounds
- **Proper annotations**: Accurate bounding boxes are crucial
- **Balanced classes**: Ensure good representation of positive and negative samples

### **2. Training Tips**
- **Start with pre-trained weights**: Use ImageNet pre-trained EfficientNet
- **Use data augmentation**: Helps with generalization
- **Monitor validation loss**: Prevent overfitting
- **Use early stopping**: Stop training when validation loss plateaus

### **3. Inference Optimization**
- **Batch processing**: Process multiple images together
- **GPU acceleration**: Use CUDA for faster inference
- **Model quantization**: Reduce model size for deployment
- **Confidence thresholds**: Adjust based on your use case

## 📚 **Further Reading**

### **Papers and References**
- [YOLO: You Only Look Once](https://arxiv.org/abs/1506.02640)
- [EfficientNet: Rethinking Model Scaling](https://arxiv.org/abs/1905.11946)
- [Object Detection: A Survey](https://arxiv.org/abs/1809.02165)

### **Related Projects**
- [YOLOv5](https://github.com/ultralytics/yolov5)
- [EfficientDet](https://github.com/google/automl/tree/master/efficientdet)
- [MMDetection](https://github.com/open-mmlab/mmdetection)

## 🤝 **Support and Contributing**

### **Getting Help**
- Check the troubleshooting section above
- Review the console output for detailed error messages
- Ensure all dependencies are properly installed

### **Contributing**
- Report bugs and issues
- Suggest improvements
- Share your trained models
- Contribute to documentation

---

## 🎉 **Conclusion**

The YOLO-Style CNN provides an excellent solution for multiple pedestrian detection with:
- **Native multiple object detection**
- **Fast inference speeds**
- **High accuracy**
- **Easy integration**

This implementation bridges the gap between traditional CNNs and modern object detection architectures, providing the best of both worlds for pedestrian detection applications.

**Happy detecting! 🚶‍♂️🚶‍♀️**
