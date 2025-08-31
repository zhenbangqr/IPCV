#!/usr/bin/env python3
"""
Test script for PASCAL VOC dataset preprocessing
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append('src')

def test_pascal_voc_preprocessing():
    """Test PASCAL VOC preprocessing"""
    print("🧪 Testing PASCAL VOC Dataset Preprocessing")
    print("=" * 50)
    
    try:
        from data_preprocessing import PedestrianDataPreprocessor
        
        # Initialize preprocessor
        preprocessor = PedestrianDataPreprocessor()
        
        # Test PASCAL VOC loading
        print("📥 Testing PASCAL VOC dataset loading...")
        dataset = preprocessor.load_pascal_voc_dataset()
        
        if dataset is None:
            print("❌ PASCAL VOC dataset not found or not properly structured")
            print("\n📋 Setup Instructions:")
            print("1. Move your VOC2012_train_val folder to: data/raw/pascal_voc/VOC2012/")
            print("2. Ensure it contains: Annotations/, ImageSets/, JPEGImages/")
            print("3. Run this test again")
            return False
        
        print("✅ PASCAL VOC dataset loaded successfully!")
        print(f"📊 Training samples: {len(dataset['X_train'])}")
        print(f"📊 Test samples: {len(dataset['X_test'])}")
        print(f"📊 Training labels shape: {dataset['y_train'].shape}")
        print(f"📊 Test labels shape: {dataset['y_test'].shape}")
        
        # Check data types
        print(f"📊 Training images shape: {dataset['X_train'].shape}")
        print(f"📊 Training images dtype: {dataset['X_train'].dtype}")
        
        # Check label distribution
        unique_labels, counts = np.unique(dataset['y_train'], return_counts=True)
        print(f"📊 Label distribution: {dict(zip(unique_labels, counts))}")
        
        print("\n✅ PASCAL VOC preprocessing test passed!")
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Error during testing: {e}")
        return False

def check_dataset_structure():
    """Check if PASCAL VOC dataset structure is correct"""
    print("\n🔍 Checking PASCAL VOC dataset structure...")
    
    voc_dir = Path("data/raw/pascal_voc/VOC2012")
    
    if not voc_dir.exists():
        print("❌ VOC2012 directory not found")
        print("   Expected: data/raw/pascal_voc/VOC2012/")
        return False
    
    # Check required directories
    required_dirs = ["Annotations", "ImageSets", "JPEGImages"]
    missing_dirs = []
    
    for dir_name in required_dirs:
        if not (voc_dir / dir_name).exists():
            missing_dirs.append(dir_name)
    
    if missing_dirs:
        print(f"❌ Missing directories: {missing_dirs}")
        return False
    
    # Check for files
    annotations_count = len(list((voc_dir / "Annotations").glob("*.xml")))
    images_count = len(list((voc_dir / "JPEGImages").glob("*.jpg")))
    
    print(f"✅ Found {annotations_count} annotation files")
    print(f"✅ Found {images_count} image files")
    
    if annotations_count == 0 or images_count == 0:
        print("❌ No annotation or image files found")
        return False
    
    # Check ImageSets structure
    imagesets_dir = voc_dir / "ImageSets" / "Main"
    if not imagesets_dir.exists():
        print("❌ ImageSets/Main directory not found")
        return False
    
    person_files = list(imagesets_dir.glob("person_*.txt"))
    if not person_files:
        print("❌ No person_*.txt files found in ImageSets/Main/")
        return False
    
    print(f"✅ Found {len(person_files)} person split files")
    
    return True

def main():
    """Main test function"""
    print("🚀 PASCAL VOC Dataset Preprocessing Test")
    print("=" * 50)
    
    # Check dataset structure first
    structure_ok = check_dataset_structure()
    
    if not structure_ok:
        print("\n⚠️  Please fix the dataset structure first")
        return
    
    # Test preprocessing
    preprocessing_ok = test_pascal_voc_preprocessing()
    
    if preprocessing_ok:
        print("\n🎉 All tests passed!")
        print("✅ Your PASCAL VOC dataset is ready for training")
        print("\n🚀 Next steps:")
        print("1. Run: python main.py --dataset pascal_voc")
        print("2. Or use the UI: python run_ui.py")
    else:
        print("\n❌ Tests failed. Please check the dataset setup.")

if __name__ == "__main__":
    import numpy as np
    main()
