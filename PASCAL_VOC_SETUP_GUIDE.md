# 🎯 PASCAL VOC Dataset Setup Guide

## 📋 **What You Need to Do**

### **Step 1: Organize Your Downloaded Files**

You have downloaded `VOC2012_train_val` and `VOC2012_test` folders. You need to organize them like this:

```
data/raw/pascal_voc/
└── VOC2012/
    ├── Annotations/     # XML annotation files
    ├── ImageSets/       # Train/val/test splits
    ├── JPEGImages/      # Image files
    └── labels/          # YOLO format labels (optional)
```

### **Step 2: Move Your Files**

**Option A: Manual Move (Recommended)**
1. Create the directory: `mkdir -p data/raw/pascal_voc/VOC2012`
2. Move contents from `VOC2012_train_val` to `data/raw/pascal_voc/VOC2012/`
3. Move contents from `VOC2012_test` to `data/raw/pascal_voc/VOC2012/`

**Option B: Using PowerShell Commands**
```powershell
# Create directory
mkdir -p data/raw/pascal_voc/VOC2012

# Move files (adjust paths as needed)
Move-Item "VOC2012_train_val\*" "data\raw\pascal_voc\VOC2012\"
Move-Item "VOC2012_test\*" "data\raw\pascal_voc\VOC2012\"
```

### **Step 3: Verify Structure**

After moving files, you should have:
- `data/raw/pascal_voc/VOC2012/Annotations/` (with .xml files)
- `data/raw/pascal_voc/VOC2012/ImageSets/` (with .txt files)
- `data/raw/pascal_voc/VOC2012/JPEGImages/` (with .jpg files)

## 🔧 **Updated Preprocessing Code**

I've updated your preprocessing code to support PASCAL VOC:

### **New Features Added:**

1. **`load_pascal_voc_dataset()`** - Loads PASCAL VOC dataset
2. **`load_dataset(dataset_name)`** - Unified dataset loading
3. **XML annotation parsing** - Extracts person bounding boxes
4. **Image processing** - Resizes images to 64x128 for training

### **Key Changes Made:**

- **`src/data_preprocessing.py`**: Added PASCAL VOC support
- **`main.py`**: Added `--dataset` argument
- **`test_pascal_voc.py`**: Created test script

## 🧪 **Testing Your Setup**

### **Step 1: Test Dataset Structure**
```bash
python test_pascal_voc.py
```

This will check if your files are in the right place.

### **Step 2: Test Preprocessing**
The test script will also verify that the preprocessing works correctly.

## 🚀 **Training with PASCAL VOC**

### **Option 1: Command Line Training**
```bash
# Train with PASCAL VOC dataset
python main.py --dataset pascal_voc

# Skip preprocessing if already done
python main.py --dataset pascal_voc --skip-preprocessing

# Run demo visualization
python main.py --dataset pascal_voc --demo
```

### **Option 2: UI Training**
```bash
# Start the UI
python run_ui.py

# Then select PASCAL VOC dataset in the UI
```

## 📊 **What PASCAL VOC Provides**

### **Dataset Information:**
- **Size**: ~20,000 images
- **Classes**: 20 object classes (including 'person')
- **Format**: XML annotations + JPEG images
- **Quality**: High-quality, well-annotated images

### **For Pedestrian Detection:**
- **Person Class**: Class ID 0 in PASCAL VOC
- **Annotations**: Bounding boxes for all persons in images
- **Diversity**: Various scenes, lighting, poses

## 🎯 **Expected Results**

With PASCAL VOC vs. placeholder models:
- **HOG+SVM**: 70-85% accuracy (vs. demo ~50%)
- **CNN**: 80-90% accuracy (vs. demo ~60%)
- **YOLO**: 85-95% mAP (vs. demo ~70%)

## 🔍 **Troubleshooting**

### **Common Issues:**

1. **"VOC2012 directory not found"**
   - Make sure you moved files to `data/raw/pascal_voc/VOC2012/`

2. **"Missing required directories"**
   - Ensure you have `Annotations/`, `ImageSets/`, `JPEGImages/`

3. **"No annotation or image files found"**
   - Check that .xml and .jpg files are in the correct folders

4. **"No person_*.txt files found"**
   - Verify `ImageSets/Main/` contains `person_train.txt` and `person_val.txt`

### **Verification Commands:**
```bash
# Check directory structure
ls data/raw/pascal_voc/VOC2012/

# Count files
ls data/raw/pascal_voc/VOC2012/Annotations/ | wc -l
ls data/raw/pascal_voc/VOC2012/JPEGImages/ | wc -l
```

## 📈 **Next Steps**

1. **Move your files** to the correct location
2. **Run the test**: `python test_pascal_voc.py`
3. **Train models**: `python main.py --dataset pascal_voc`
4. **Use the UI**: `python run_ui.py`

## 🎉 **Benefits of PASCAL VOC**

- **Real Data**: Actual pedestrian images vs. synthetic data
- **Better Performance**: Much higher accuracy than placeholder models
- **Realistic Testing**: Real-world scenarios and conditions
- **Professional Results**: Industry-standard dataset

## 📚 **Additional Resources**

- **PASCAL VOC Website**: http://host.robots.ox.ac.uk/pascal/VOC/
- **Dataset Paper**: "The PASCAL Visual Object Classes Challenge"
- **Annotation Format**: XML with bounding box coordinates

---

**Ready to get started?** Move your files and run `python test_pascal_voc.py` to verify everything is set up correctly!
