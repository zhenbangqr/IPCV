# 🎯 Pedestrian Detection Dataset Guide

This guide helps you find and use real datasets to train your pedestrian detection models properly.

## 📊 **Recommended Datasets**

### **1. INRIA Person Dataset** ⭐ **Best for Beginners**
- **Size**: ~1,800 positive images, ~1,200 negative images
- **Format**: 64x128 pixel pedestrian images
- **Download**: [INRIA Person Dataset](http://pascal.inrialpes.fr/data/human/)
- **Pros**: Small, well-structured, perfect for learning
- **Cons**: Limited size, older format
- **Best for**: HOG+SVM, CNN, baseline comparisons

### **2. Caltech Pedestrian Dataset** ⭐ **Best for Real-world**
- **Size**: ~250,000 frames with 350,000+ bounding boxes
- **Format**: Video sequences with annotations
- **Download**: [Caltech Pedestrian Dataset](http://www.vision.caltech.edu/Image_Datasets/CaltechPedestrians/)
- **Pros**: Large, real-world scenarios, video sequences
- **Cons**: Large download size, complex annotations
- **Best for**: Real-world scenarios, video analysis, YOLO

### **3. CityPersons Dataset** ⭐ **Best for Urban Scenarios**
- **Size**: ~5,000 images with 35,000+ pedestrians
- **Format**: High-resolution urban street images
- **Download**: [CityPersons Dataset](https://github.com/cvgroup-njust/CityPersons)
- **Pros**: High quality, urban focus, modern format
- **Cons**: Requires registration, large size
- **Best for**: Urban environments, modern deep learning, YOLO

### **4. EuroCity Persons Dataset**
- **Size**: ~47,300 images with 238,200+ person instances
- **Format**: Multi-city European traffic scenes
- **Download**: [EuroCity Persons](https://eurocity-dataset.tudelft.nl/)
- **Pros**: European focus, diverse conditions, large scale
- **Cons**: Very large download, complex setup
- **Best for**: European traffic scenarios, diverse conditions

### **5. WiderPerson Dataset**
- **Size**: ~13,382 images with 400,000+ annotations
- **Format**: Crowded scenes with multiple person types
- **Download**: [WiderPerson Dataset](http://www.cbsr.ia.ac.cn/users/sfzhang/WiderPerson/)
- **Pros**: Crowded scenes, multiple person types
- **Cons**: Complex annotations, large size
- **Best for**: Crowded scenes, multiple person detection

## 🚀 **Quick Start Guide**

### **Step 1: Choose Your Dataset**
- **Beginner**: Start with INRIA
- **Intermediate**: Try CityPersons
- **Advanced**: Use Caltech or EuroCity

### **Step 2: Download and Setup**

#### **For INRIA Dataset:**
```bash
# 1. Visit: http://pascal.inrialpes.fr/data/human/
# 2. Download the dataset
# 3. Extract to: data/raw/inria/
# 4. Run: python main.py --skip-preprocessing
```

#### **For CityPersons Dataset:**
```bash
# 1. Visit: https://github.com/cvgroup-njust/CityPersons
# 2. Follow their download instructions
# 3. Extract to: data/raw/citypersons/
# 4. Update data_preprocessing.py to handle the format
```

### **Step 3: Update Your Code**

You'll need to modify `src/data_preprocessing.py` to handle your chosen dataset:

```python
def load_dataset(self, dataset_name='inria'):
    """Load different datasets"""
    if dataset_name == 'inria':
        return self.load_inria_dataset()
    elif dataset_name == 'citypersons':
        return self.load_citypersons_dataset()
    elif dataset_name == 'caltech':
        return self.load_caltech_dataset()
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
```

## 📁 **Expected Directory Structure**

After downloading, your `data/raw/` directory should look like:

```
data/raw/
├── inria/
│   ├── Train/
│   │   ├── pos/          # Positive pedestrian images
│   │   └── neg/          # Negative (non-pedestrian) images
│   └── Test/
│       ├── pos/
│       └── neg/
├── citypersons/
│   ├── leftImg8bit/
│   ├── gtFine/
│   └── annotations/
└── caltech/
    ├── annotations/
    └── images/
```

## 🎯 **Dataset-Specific Training Commands**

### **Train with INRIA:**
```bash
python main.py --dataset inria
```

### **Train with CityPersons:**
```bash
python main.py --dataset citypersons
```

### **Train with Caltech:**
```bash
python main.py --dataset caltech
```

## 📈 **Expected Performance Improvements**

With real datasets, you should see:

| Model | Placeholder Performance | Real Dataset Performance |
|-------|------------------------|-------------------------|
| HOG+SVM | Demo detections | 70-85% accuracy |
| CNN | Demo detections | 80-90% accuracy |
| YOLO | Demo detections | 85-95% mAP |

## 🔧 **Troubleshooting**

### **Common Issues:**

1. **Dataset not found**: Check directory structure matches expected format
2. **Memory errors**: Use smaller batch sizes or dataset subset
3. **Format errors**: Check image formats and annotations
4. **Download issues**: Use alternative download links or mirrors

### **Getting Help:**

- Check dataset-specific documentation
- Look for dataset-specific preprocessing scripts
- Use smaller subsets for testing
- Check file permissions and paths

## 📚 **Additional Resources**

### **Dataset Papers:**
- INRIA: [Histograms of Oriented Gradients for Human Detection](https://ieeexplore.ieee.org/document/1467360)
- Caltech: [Pedestrian Detection: A Benchmark](https://ieeexplore.ieee.org/document/5206631)
- CityPersons: [CityPersons: A Diverse Dataset for Pedestrian Detection](https://arxiv.org/abs/1702.05693)

### **Preprocessing Tools:**
- [COCO API](https://github.com/cocodataset/cocoapi) for COCO format datasets
- [Pascal VOC](http://host.robots.ox.ac.uk/pascal/VOC/) tools
- [OpenCV](https://opencv.org/) for image processing

### **Alternative Datasets:**
- [PASCAL VOC](http://host.robots.ox.ac.uk/pascal/VOC/) - General object detection
- [COCO](https://cocodataset.org/) - Large-scale object detection
- [Open Images](https://storage.googleapis.com/openimages/web/index.html) - Google's dataset

## 🎉 **Next Steps**

1. **Choose a dataset** based on your needs
2. **Download and extract** to the correct directory
3. **Update preprocessing code** to handle the format
4. **Train your models** with real data
5. **Evaluate performance** and compare results
6. **Iterate and improve** your models

Remember: Real datasets will significantly improve your model performance compared to placeholder models!
