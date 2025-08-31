# 🎯 Accessible Pedestrian Detection Datasets

Since INRIA is often inaccessible, here are excellent alternatives that are much easier to download and use.

## 📊 **Top Accessible Datasets**

### **1. CityPersons Dataset** ⭐⭐⭐⭐⭐ **Most Accessible**
- **Download**: [CityPersons GitHub](https://github.com/cvgroup-njust/CityPersons)
- **Size**: ~5,000 images, 35,000+ pedestrians
- **Format**: High-resolution urban street images
- **Access**: Free, GitHub + Cityscapes registration
- **Setup Time**: 30-60 minutes
- **Best for**: Modern deep learning, YOLO, urban scenarios

**Quick Setup:**
```bash
# 1. Visit: https://github.com/cvgroup-njust/CityPersons
# 2. Follow their README instructions
# 3. Download from Cityscapes: https://www.cityscapes-dataset.com/
# 4. Extract to: data/raw/citypersons/
```

### **2. PASCAL VOC Dataset** ⭐⭐⭐⭐⭐ **Easiest Access**
- **Download**: [PASCAL VOC](http://host.robots.ox.ac.uk/pascal/VOC/)
- **Size**: ~20,000 images (includes persons)
- **Format**: General object detection
- **Access**: Free, direct download
- **Setup Time**: 15-30 minutes
- **Best for**: General object detection, includes pedestrians

**Quick Setup:**
```bash
# 1. Visit: http://host.robots.ox.ac.uk/pascal/VOC/
# 2. Download VOC2007 or VOC2012
# 3. Extract to: data/raw/pascal_voc/
```

### **3. WiderPerson Dataset** ⭐⭐⭐⭐ **Direct Download**
- **Download**: [WiderPerson](http://www.cbsr.ia.ac.cn/users/sfzhang/WiderPerson/)
- **Size**: ~13,382 images, 400,000+ annotations
- **Format**: Crowded scenes with multiple person types
- **Access**: Free, direct download
- **Setup Time**: 30-45 minutes
- **Best for**: Crowded scenes, multiple person detection

### **4. Caltech Pedestrian Dataset** ⭐⭐⭐⭐ **Well-Documented**
- **Download**: [Caltech Dataset](http://www.vision.caltech.edu/Image_Datasets/CaltechPedestrians/)
- **Size**: ~250,000 frames, 350,000+ bounding boxes
- **Format**: Video sequences with annotations
- **Access**: Free, direct download
- **Setup Time**: 60-90 minutes (large size)
- **Best for**: Real-world scenarios, video analysis

## 🚀 **Quick Start Guide**

### **Option 1: Start with PASCAL VOC (Easiest)**
```bash
# 1. Download PASCAL VOC 2007 or 2012
# 2. Extract to data/raw/pascal_voc/
# 3. Update data_preprocessing.py to handle VOC format
# 4. Run: python main.py --dataset pascal_voc
```

### **Option 2: Use CityPersons (Recommended)**
```bash
# 1. Visit CityPersons GitHub
# 2. Follow their setup instructions
# 3. Download from Cityscapes
# 4. Extract to data/raw/citypersons/
# 5. Run: python main.py --dataset citypersons
```

### **Option 3: Try WiderPerson (Direct Download)**
```bash
# 1. Visit WiderPerson website
# 2. Download directly
# 3. Extract to data/raw/widerperson/
# 4. Run: python main.py --dataset widerperson
```

## 📁 **Expected Directory Structures**

### **CityPersons:**
```
data/raw/citypersons/
├── leftImg8bit/
│   ├── train/
│   ├── val/
│   └── test/
├── gtFine/
│   ├── train/
│   ├── val/
│   └── test/
└── annotations/
    ├── train.json
    ├── val.json
    └── test.json
```

### **PASCAL VOC:**
```
data/raw/pascal_voc/
├── VOC2007/
│   ├── Annotations/
│   ├── ImageSets/
│   ├── JPEGImages/
│   └── labels/
└── VOC2012/
    ├── Annotations/
    ├── ImageSets/
    ├── JPEGImages/
    └── labels/
```

### **WiderPerson:**
```
data/raw/widerperson/
├── images/
├── annotations/
└── train_val/
```

## 🎯 **Dataset Comparison**

| Dataset | Accessibility | Size | Quality | Setup Time | Best For |
|---------|---------------|------|---------|------------|----------|
| **CityPersons** | ⭐⭐⭐⭐⭐ | Medium | High | 30-60 min | Urban, Deep Learning |
| **PASCAL VOC** | ⭐⭐⭐⭐⭐ | Medium | Good | 15-30 min | General Detection |
| **WiderPerson** | ⭐⭐⭐⭐ | Medium | Good | 30-45 min | Crowded Scenes |
| **Caltech** | ⭐⭐⭐⭐ | Large | High | 60-90 min | Video, Research |

## 🔧 **Implementation Steps**

### **Step 1: Choose Your Dataset**
- **Beginner**: PASCAL VOC (easiest)
- **Intermediate**: CityPersons (recommended)
- **Advanced**: Caltech or WiderPerson

### **Step 2: Download and Extract**
Follow the download instructions for your chosen dataset.

### **Step 3: Update Preprocessing Code**
Modify `src/data_preprocessing.py` to handle your dataset:

```python
def load_dataset(self, dataset_name='citypersons'):
    """Load different datasets"""
    if dataset_name == 'citypersons':
        return self.load_citypersons_dataset()
    elif dataset_name == 'pascal_voc':
        return self.load_pascal_voc_dataset()
    elif dataset_name == 'widerperson':
        return self.load_widerperson_dataset()
    elif dataset_name == 'caltech':
        return self.load_caltech_dataset()
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
```

### **Step 4: Train Your Models**
```bash
# For CityPersons
python main.py --dataset citypersons

# For PASCAL VOC
python main.py --dataset pascal_voc

# For WiderPerson
python main.py --dataset widerperson
```

## 📈 **Expected Performance**

With these datasets vs. placeholder models:
- **HOG+SVM**: Demo → 70-85% accuracy
- **CNN**: Demo → 80-90% accuracy
- **YOLO**: Demo → 85-95% mAP

## 🔗 **Direct Download Links**

### **CityPersons:**
- GitHub: https://github.com/cvgroup-njust/CityPersons
- Cityscapes: https://www.cityscapes-dataset.com/

### **PASCAL VOC:**
- VOC2007: http://host.robots.ox.ac.uk/pascal/VOC/voc2007/
- VOC2012: http://host.robots.ox.ac.uk/pascal/VOC/voc2012/

### **WiderPerson:**
- Direct: http://www.cbsr.ia.ac.cn/users/sfzhang/WiderPerson/

### **Caltech:**
- Direct: http://www.vision.caltech.edu/Image_Datasets/CaltechPedestrians/

## 🎉 **Recommendations**

### **For Beginners:**
1. Start with **PASCAL VOC** (easiest access)
2. Move to **CityPersons** for better results

### **For Production:**
1. Use **CityPersons** (best quality)
2. Consider **WiderPerson** for crowded scenes

### **For Research:**
1. Use **Caltech** (large scale)
2. Combine multiple datasets

## ⚠️ **Important Notes**

- All these datasets are more accessible than INRIA
- CityPersons requires Cityscapes registration (free)
- PASCAL VOC is the easiest to get started
- Caltech is large but well-documented
- WiderPerson is good for crowded scenarios

## 🚀 **Next Steps**

1. **Choose a dataset** from the options above
2. **Download and extract** to the correct directory
3. **Update preprocessing code** to handle the format
4. **Train your models** with real data
5. **Compare performance** with placeholder models

Remember: Any of these datasets will give you much better results than placeholder models!
