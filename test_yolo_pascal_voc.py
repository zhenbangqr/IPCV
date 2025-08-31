"""
Test script to verify YOLO-Style CNN works with Pascal VOC data
"""

import sys
import os

# Add src to path
sys.path.append('src')

def test_yolo_pascal_voc():
    """Test YOLO-Style CNN with Pascal VOC data"""
    print("🧪 Testing YOLO-Style CNN with Pascal VOC data...")
    
    try:
        # Step 1: Test data preprocessing
        print("Step 1: Testing Pascal VOC data loading...")
        from data_preprocessing import PedestrianDataPreprocessor
        
        preprocessor = PedestrianDataPreprocessor()
        dataset = preprocessor.load_pascal_voc_dataset()
        
        if dataset is None:
            print("❌ Failed to load Pascal VOC dataset")
            return False
        
        print(f"✅ Pascal VOC dataset loaded successfully!")
        print(f"   Training samples: {len(dataset['X_train'])}")
        print(f"   Test samples: {len(dataset['X_test'])}")
        
        # Step 2: Test YOLO-Style CNN dataset
        print("Step 2: Testing YOLO-Style CNN dataset creation...")
        from yolo_style_cnn import YOLOStylePascalVOCDataset
        import albumentations as A
        from albumentations.pytorch import ToTensorV2
        
        # Create transforms
        transform = A.Compose([
            A.Resize(height=224, width=224),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        # Create dataset
        yolo_dataset = YOLOStylePascalVOCDataset(
            dataset_dict={'X_train': dataset['X_train'][:10], 'y_train': dataset['y_train'][:10]},
            transform=transform
        )
        
        print(f"✅ YOLO-Style CNN dataset created successfully!")
        print(f"   Dataset size: {len(yolo_dataset)}")
        
        # Step 3: Test data loading
        print("Step 3: Testing data loading...")
        from torch.utils.data import DataLoader
        
        dataloader = DataLoader(yolo_dataset, batch_size=2, shuffle=True)
        
        for batch_idx, (images, targets) in enumerate(dataloader):
            print(f"   Batch {batch_idx}: images shape: {images.shape}, targets shape: {targets.shape}")
            break
        
        print("✅ Data loading successful!")
        
        # Step 4: Test model creation and forward pass
        print("Step 4: Testing model creation and forward pass...")
        from yolo_style_cnn import YOLOStyleCNN
        
        model = YOLOStyleCNN()
        
        # Test forward pass
        import torch
        with torch.no_grad():
            output = model(images)
            print(f"   Model output shape: {output.shape}")
        
        print("✅ Model forward pass successful!")
        
        # Step 5: Test detector creation
        print("Step 5: Testing detector creation...")
        from yolo_style_cnn import YOLOStyleDetector
        
        detector = YOLOStyleDetector()
        print("✅ Detector creation successful!")
        
        print("\n🎉 All tests passed! YOLO-Style CNN works with Pascal VOC data.")
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("🚀 Testing YOLO-Style CNN with Pascal VOC Data...")
    print("=" * 60)
    
    success = test_yolo_pascal_voc()
    
    print("=" * 60)
    if success:
        print("✅ YOLO-Style CNN is ready to work with Pascal VOC data!")
        print("\nTo use in UI:")
        print("1. Start the UI: python run_ui.py")
        print("2. Go to Training tab")
        print("3. Select 'PASCAL VOC 2012' dataset")
        print("4. Click '🎯 Train YOLO-Style CNN' button")
    else:
        print("❌ YOLO-Style CNN needs fixes for Pascal VOC data")
