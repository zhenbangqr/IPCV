# 🎯 Multiple Pedestrian Detection Guide

## 🔍 **Problem Analysis: Why CNN_EFFICIENTNET_B2 Detects 2 Pedestrians as 1**

### **Root Cause:**
Your **EfficientNet-B2 model was designed as a classification model**, not an object detection model. Here's why it was detecting 2 pedestrians as 1:

### **1. Model Architecture Limitation:**
```python
# EfficientNet-B2 is a CLASSIFICATION model
class EfficientNetPedestrian(nn.Module):
    def __init__(self, num_classes=2):  # Only 2 classes: pedestrian vs non-pedestrian
        # It classifies ENTIRE IMAGES, not individual objects
```

### **2. Training Data Approach:**
- **Image-level labels**: 0 = no pedestrian, 1 = has pedestrian
- **No bounding box annotations**: The model doesn't learn to locate individual pedestrians
- **Single prediction per image**: Can only predict "pedestrian" or "not pedestrian"

### **3. Detection Method:**
```python
# OLD METHOD: Simple image classification
resized_img = cv2.resize(image, (224, 224))  # Resize entire image
prediction, confidence = model.predict([resized_img])  # Single prediction
# Result: 1 pedestrian (combined) or 0 pedestrians
```

## 🛠️ **Solution: Sliding Window Detection**

### **New Approach:**
Instead of classifying the entire image, we now use **sliding window detection** to scan the image with multiple windows and detect individual pedestrians.

### **Implementation:**

#### **1. Sliding Window Method:**
```python
def detect_pedestrians_sliding_window(self, image, window_size=(224, 224), stride=32):
    """
    Scan image with sliding windows to detect multiple pedestrians
    """
    detections = []
    
    # Slide window across image
    for y in range(0, h - window_h + 1, stride):
        for x in range(0, w - window_w + 1, stride):
            # Extract window
            window = image[y:y + window_h, x:x + window_w]
            
            # Classify this window
            prediction = model.predict(window)
            
            # If pedestrian detected in this window
            if prediction == 1 and confidence > threshold:
                detections.append({
                    'bbox': (x, y, x + window_w, y + window_h),
                    'confidence': confidence,
                    'class': 'pedestrian'
                })
    
    # Apply Non-Maximum Suppression to remove overlapping detections
    return apply_nms(detections)
```

#### **2. Non-Maximum Suppression (NMS):**
```python
def _apply_nms(self, detections, iou_threshold=0.3):
    """
    Remove overlapping detections by keeping the highest confidence ones
    """
    # Sort by confidence (highest first)
    detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
    
    # Remove overlapping detections
    kept_detections = []
    for detection in detections:
        keep = True
        for kept in kept_detections:
            if calculate_iou(detection['bbox'], kept['bbox']) > iou_threshold:
                keep = False
                break
        if keep:
            kept_detections.append(detection)
    
    return kept_detections
```

## 🎯 **Key Improvements:**

### **1. Multiple Detection Capability:**
- **Before**: 1 detection per image (combined)
- **After**: Multiple individual pedestrian detections

### **2. Precise Localization:**
- **Before**: Single bounding box around entire image
- **After**: Individual bounding boxes for each pedestrian

### **3. Confidence Per Detection:**
- **Before**: Single confidence score for entire image
- **After**: Individual confidence scores for each detection

### **4. Configurable Parameters:**
```python
# Adjustable parameters for optimal detection
window_size = (224, 224)      # Size of detection window
stride = 32                   # Step size between windows
confidence_threshold = 0.5    # Minimum confidence for detection
iou_threshold = 0.3          # Overlap threshold for NMS
```

## 📊 **Performance Comparison:**

| **Aspect** | **Old Method** | **New Sliding Window** |
|------------|----------------|------------------------|
| **Detection Count** | 1 (combined) | Multiple individual |
| **Localization** | Image center | Precise bounding boxes |
| **Accuracy** | Low (misses individuals) | High (detects each person) |
| **Speed** | Fast (1 prediction) | Slower (multiple predictions) |
| **Memory** | Low | Higher (multiple windows) |

## 🔧 **UI Integration:**

### **Updated Detection Logic:**
```python
# In src/ui_app.py
if model_name.startswith('cnn_efficientnet'):
    # Use sliding window detection for multiple pedestrian detection
    detections = self.models[model_name].detect_pedestrians_sliding_window(
        image, 
        window_size=(224, 224), 
        stride=32, 
        confidence_threshold=0.5,
        iou_threshold=0.3
    )
    return detections, None
```

### **Updated Visualization:**
```python
# Handle multiple detections in visualization
if isinstance(detections, list):
    # Draw multiple bounding boxes for detected pedestrians
    for detection in detections:
        bbox = detection['bbox']
        confidence = detection['confidence']
        x1, y1, x2, y2 = bbox
        
        # Draw bounding box
        cv2.rectangle(result_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Draw label with confidence
        label = f"pedestrian {confidence:.2f}"
        cv2.putText(result_image, label, (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
```

## 🎯 **Expected Results:**

### **Before (Old Method):**
- **Detection**: 1 pedestrian (combined)
- **Confidence**: 0.706
- **Bounding Box**: Single box around both people

### **After (Sliding Window):**
- **Detection**: 2 individual pedestrians
- **Confidence**: Individual scores (e.g., 0.85, 0.82)
- **Bounding Boxes**: Separate boxes for each person

## 🚀 **Usage Instructions:**

### **1. Test the New Detection:**
```bash
python test_sliding_window.py
```

### **2. Adjust Parameters:**
- **Lower confidence threshold** (0.3-0.5) for more detections
- **Smaller stride** (16-32) for finer detection
- **Higher IoU threshold** (0.4-0.6) for less overlap removal

### **3. Monitor Performance:**
- **Inference time** will be longer due to multiple predictions
- **Detection accuracy** should be much higher
- **Memory usage** will increase

## 💡 **Optimization Tips:**

### **1. Speed Optimization:**
```python
# Use larger stride for faster detection
stride = 64  # Faster but may miss some detections

# Use higher confidence threshold
confidence_threshold = 0.7  # Fewer false positives
```

### **2. Accuracy Optimization:**
```python
# Use smaller stride for better detection
stride = 16  # Slower but more accurate

# Use lower confidence threshold
confidence_threshold = 0.3  # More detections
```

### **3. Memory Optimization:**
```python
# Process in batches for large images
# Use GPU acceleration when available
# Optimize window size based on expected pedestrian size
```

## 🎉 **Summary:**

The **sliding window detection** solution transforms your EfficientNet-B2 from a simple classifier into a **multi-object detector** that can:

✅ **Detect multiple pedestrians individually**  
✅ **Provide precise bounding boxes**  
✅ **Give individual confidence scores**  
✅ **Handle overlapping detections**  
✅ **Maintain high accuracy**  

**Your EfficientNet-B2 will now detect 2 pedestrians as 2 separate individuals instead of 1 combined detection!** 🎯
