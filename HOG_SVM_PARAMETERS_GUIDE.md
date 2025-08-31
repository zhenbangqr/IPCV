# 🔍 HOG+SVM Parameters Guide

## 🎯 Overview
HOG+SVM (Histogram of Oriented Gradients + Support Vector Machine) has different parameters than CNN. This guide explains each parameter and how it affects model accuracy.

## 🤖 **SVM Parameters**

### 🎯 **SVM C (Regularization)**
**What it is**: Controls the trade-off between achieving a low training error and a low testing error
**Values**: 0.1, 1.0, 10.0, 100.0
**Impact on Accuracy**:
- ✅ **Higher C (10.0, 100.0)**: Less regularization, more complex model, potentially better training accuracy
- ⚠️ **Too high C**: Risk of overfitting, poor generalization
- ✅ **Lower C (0.1, 1.0)**: More regularization, simpler model, better generalization
- 🎯 **Recommended**: Start with 1.0, adjust based on validation performance

### 🔧 **SVM Kernel**
**What it is**: Function that transforms data into higher-dimensional space
**Values**: 'rbf' (Radial Basis Function), 'linear'
**Impact on Accuracy**:
- ✅ **RBF Kernel**: Better for non-linear data, generally higher accuracy for complex patterns
- ✅ **Linear Kernel**: Faster training, good for linearly separable data
- 🎯 **Recommended**: 'rbf' for most pedestrian detection tasks

### 🌟 **SVM Gamma**
**What it is**: Kernel coefficient for 'rbf' kernel (defines how far the influence of a single training example reaches)
**Values**: 'scale', 'auto', 0.001, 0.01, 0.1
**Impact on Accuracy**:
- ✅ **'scale'**: 1 / (n_features * X.var()) - adaptive to data scale
- ✅ **'auto'**: 1 / n_features - simpler scaling
- ✅ **Lower values (0.001, 0.01)**: Larger influence radius, smoother decision boundary
- ✅ **Higher values (0.1)**: Smaller influence radius, more complex decision boundary
- 🎯 **Recommended**: 'scale' for most cases

### 🔍 **Optimize Hyperparameters**
**What it is**: Use GridSearchCV to automatically find the best C, gamma, and kernel combination
**Impact on Accuracy**:
- ✅ **Enabled**: Automatically finds optimal parameters, usually higher accuracy
- ⚠️ **Trade-off**: Much longer training time
- 🎯 **Recommended**: Enable for final training, disable for quick testing

### 📊 **Cross-Validation Folds**
**What it is**: Number of folds for cross-validation during training
**Values**: 3, 5, 10
**Impact on Accuracy**:
- ✅ **More folds (10)**: Better validation estimate, more reliable accuracy assessment
- ⚠️ **Trade-off**: Slower training
- 🎯 **Recommended**: 5 folds (good balance)

## 🔍 **HOG Parameters**

### 🪟 **Window Size**
**What it is**: Size of the detection window for HOG feature extraction
**Values**: (64, 128), (96, 160), (128, 256)
**Impact on Accuracy**:
- ✅ **(64, 128)**: Standard pedestrian aspect ratio, good for most cases
- ✅ **(96, 160)**: Larger window, captures more context
- ✅ **(128, 256)**: Much larger window, good for distant pedestrians
- 🎯 **Recommended**: (64, 128) for standard pedestrian detection

### 📦 **Block Size**
**What it is**: Size of HOG blocks for normalization
**Values**: (8, 8), (16, 16), (32, 32)
**Impact on Accuracy**:
- ✅ **(16, 16)**: Standard size, good balance
- ✅ **(8, 8)**: Smaller blocks, more detailed features
- ✅ **(32, 32)**: Larger blocks, more robust to lighting changes
- 🎯 **Recommended**: (16, 16) for most cases

### 🧱 **Cell Size**
**What it is**: Size of HOG cells for gradient histogram computation
**Values**: (4, 4), (8, 8), (16, 16)
**Impact on Accuracy**:
- ✅ **(8, 8)**: Standard size, good balance of detail and robustness
- ✅ **(4, 4)**: Smaller cells, more detailed features, sensitive to noise
- ✅ **(16, 16)**: Larger cells, more robust, less detailed
- 🎯 **Recommended**: (8, 8) for most cases

### 📊 **Number of Bins**
**What it is**: Number of orientation bins for gradient histogram
**Values**: 6, 9, 12
**Impact on Accuracy**:
- ✅ **9 bins**: Standard, good balance of detail and efficiency
- ✅ **6 bins**: Fewer bins, faster computation, less detailed
- ✅ **12 bins**: More bins, more detailed orientation information
- 🎯 **Recommended**: 9 bins for most cases

## 🎯 **Accuracy Optimization Strategy**

### 🚀 **For Maximum Accuracy**:
```python
# SVM Parameters
svm_c = 10.0              # Higher regularization for complex patterns
svm_kernel = 'rbf'        # Better for non-linear data
svm_gamma = 'scale'       # Adaptive scaling
optimize_hyperparams = True  # Find optimal parameters automatically
cross_validation = 10     # More reliable validation

# HOG Parameters
hog_winsize = (64, 128)   # Standard pedestrian aspect ratio
hog_blocksize = (16, 16)  # Good balance
hog_cellsize = (8, 8)     # Standard detail level
hog_nbins = 9             # Standard orientation bins
```

### ⚡ **For Fast Training**:
```python
# SVM Parameters
svm_c = 1.0               # Standard regularization
svm_kernel = 'linear'     # Faster training
svm_gamma = 'auto'        # Simple scaling
optimize_hyperparams = False  # Skip optimization
cross_validation = 3      # Fewer folds

# HOG Parameters
hog_winsize = (64, 128)   # Standard size
hog_blocksize = (16, 16)  # Standard size
hog_cellsize = (8, 8)     # Standard size
hog_nbins = 9             # Standard bins
```

### 🎯 **For Balanced Performance**:
```python
# SVM Parameters
svm_c = 1.0               # Balanced regularization
svm_kernel = 'rbf'        # Good accuracy
svm_gamma = 'scale'       # Adaptive scaling
optimize_hyperparams = False  # Manual tuning
cross_validation = 5      # Balanced validation

# HOG Parameters
hog_winsize = (64, 128)   # Standard size
hog_blocksize = (16, 16)  # Standard size
hog_cellsize = (8, 8)     # Standard size
hog_nbins = 9             # Standard bins
```

## 📊 **Parameter Impact Summary**

| Parameter | Higher Value | Lower Value | Best for Accuracy |
|-----------|-------------|-------------|-------------------|
| **SVM C** | Less regularization, complex model | More regularization, simple model | **10.0** (with validation) |
| **SVM Kernel** | RBF (complex patterns) | Linear (simple patterns) | **RBF** (most cases) |
| **SVM Gamma** | Complex boundaries | Smooth boundaries | **'scale'** (adaptive) |
| **Window Size** | Larger context | Smaller context | **(64, 128)** (standard) |
| **Block Size** | More robust | More detailed | **(16, 16)** (balanced) |
| **Cell Size** | More robust | More detailed | **(8, 8)** (balanced) |
| **Number of Bins** | More detailed | Less detailed | **9** (standard) |

## 🎉 **Key Takeaways**

1. **SVM C**: Higher values generally improve accuracy but risk overfitting
2. **RBF Kernel**: Usually better than linear for pedestrian detection
3. **HOG Parameters**: Standard values (64x128 window, 16x16 blocks, 8x8 cells, 9 bins) work well
4. **Hyperparameter Optimization**: Enable for best results, but increases training time
5. **Cross-Validation**: More folds = more reliable accuracy assessment

**🎯 The key is finding the right balance between model complexity and generalization!**
