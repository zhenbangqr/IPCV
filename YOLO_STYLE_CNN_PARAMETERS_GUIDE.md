# YOLO-Style CNN Parameters Guide

## 🎯 Where to Find YOLO-Style CNN Parameters

The YOLO-Style CNN parameters are now fully integrated into the UI training interface, just like the other models.

## 📍 Location in UI

### **Step 1: Navigate to Training Tab**
1. Start the UI: `python run_ui.py`
2. Go to the **"📈 Training"** tab

### **Step 2: Find the Parameters Tab**
In the **"⚙️ Training Parameters"** section, you'll see tabs for different models:
- 🤖 Original CNN Parameters
- 🚀 Improved CNN Parameters  
- **🎯 YOLO-Style CNN Parameters** ← **This is where you configure YOLO-Style CNN**
- 🔍 HOG+SVM Parameters

### **Step 3: Configure YOLO-Style CNN Parameters**
Click on the **"🎯 YOLO-Style CNN Parameters"** tab to access all the parameters:

## ⚙️ Available Parameters

### **Basic Parameters:**
- **YOLO-Style CNN Epochs**: 10-100 (default: 50)
- **YOLO-Style CNN Batch Size**: [4, 8, 16, 32] (default: 8)
- **YOLO-Style CNN Learning Rate**: [1e-4, 3e-4, 1e-3, 3e-3] (default: 1e-3)
- **Grid Size**: [7, 14, 28] (default: 7)

### **Advanced Options:**
- **YOLO Label Smoothing**: Enable/disable label smoothing
- **YOLO Weight Decay**: Enable/disable weight decay regularization
- **YOLO Advanced LR Scheduler**: Use cosine annealing vs step scheduler
- **YOLO Advanced Augmentation**: Enable advanced data augmentation
- **Coordinate Loss Weight**: 1.0-10.0 (default: 5.0)
- **No-Object Loss Weight**: 0.1-1.0 (default: 0.5)

## 🚀 How to Train

### **Step 1: Select Dataset**
Choose **"PASCAL VOC 2012"** from the dataset dropdown

### **Step 2: Configure Parameters**
1. Click **"🎯 YOLO-Style CNN Parameters"** tab
2. Adjust the parameters as needed
3. The parameters will be automatically used when training

### **Step 3: Start Training**
Click the **"🎯 Train YOLO-Style CNN"** button in the training controls

## 📊 Parameter Descriptions

### **Basic Parameters:**
- **Epochs**: Number of complete passes through the training data
- **Batch Size**: Number of samples processed together (smaller = more memory efficient)
- **Learning Rate**: Step size for gradient descent (higher = faster but less stable)
- **Grid Size**: Size of detection grid (7x7, 14x14, or 28x28)

### **Advanced Options:**
- **Label Smoothing**: Reduces overconfidence in predictions
- **Weight Decay**: Prevents overfitting through regularization
- **Advanced LR Scheduler**: Better learning rate scheduling for convergence
- **Advanced Augmentation**: More aggressive data augmentation for better generalization
- **Coordinate Loss Weight**: How much to weight bounding box coordinate accuracy
- **No-Object Loss Weight**: How much to weight background/no-object predictions

## 🎯 Recommended Settings

### **For Quick Testing:**
- Epochs: 20
- Batch Size: 8
- Learning Rate: 1e-3
- Grid Size: 7
- All advanced options: Enabled

### **For Best Performance:**
- Epochs: 50-100
- Batch Size: 16
- Learning Rate: 1e-3
- Grid Size: 7
- All advanced options: Enabled
- Coordinate Loss Weight: 5.0
- No-Object Loss Weight: 0.5

### **For Memory-Constrained Systems:**
- Epochs: 30
- Batch Size: 4
- Learning Rate: 1e-3
- Grid Size: 7
- Advanced augmentation: Disabled

## 🔄 Parameter Integration

All parameters are automatically passed to the training function:
- ✅ Parameters from UI → Training function
- ✅ Real-time progress tracking
- ✅ Performance metrics generation
- ✅ Model saving with configured parameters

## 📈 Monitoring Training

During training, you'll see:
- **Real-time progress bars**
- **Epoch-by-epoch metrics**
- **Training and validation loss**
- **Final performance evaluation**

## 🎉 Ready to Use

The YOLO-Style CNN parameters are now fully integrated into the UI, making it easy to:
- Configure all parameters through the web interface
- Experiment with different settings
- Monitor training progress
- Compare performance with other models

**All parameters are accessible in the "🎯 YOLO-Style CNN Parameters" tab!** 🚀
