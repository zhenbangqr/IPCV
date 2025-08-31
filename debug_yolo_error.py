"""
Debug script to identify the exact source of the YOLO-Style CNN dimension error
"""

import sys
import os
import traceback

# Add src to path
sys.path.append('src')

def debug_yolo_training():
    """Debug the YOLO training process step by step"""
    print("🔍 Debugging YOLO-Style CNN training...")
    
    try:
        # Step 1: Test model creation
        print("Step 1: Testing model creation...")
        from src.yolo_style_cnn import YOLOStyleCNN, YOLOStyleDetector
        model = YOLOStyleCNN()
        print("✅ Model creation successful")
        
        # Step 2: Test forward pass
        print("Step 2: Testing forward pass...")
        import torch
        x = torch.randn(1, 3, 224, 224)
        output = model(x)
        print(f"✅ Forward pass successful, output shape: {output.shape}")
        
        # Step 3: Test detector creation
        print("Step 3: Testing detector creation...")
        detector = YOLOStyleDetector()
        print("✅ Detector creation successful")
        
        # Step 4: Test training data creation
        print("Step 4: Testing training data creation...")
        from train_yolo_style_cnn import create_sample_annotations, create_sample_images, setup_data_transforms
        from src.yolo_style_cnn import YOLOStyleDataset
        from torch.utils.data import DataLoader
        
        # Create sample data
        if not os.path.exists('data/annotations.json'):
            create_sample_annotations()
            create_sample_images()
        
        # Setup transforms
        train_transform, val_transform = setup_data_transforms()
        
        # Create datasets
        train_dataset = YOLOStyleDataset(
            images_dir='data/images',
            annotations_file='data/annotations.json',
            grid_size=7,
            transform=train_transform
        )
        
        print(f"✅ Dataset creation successful, {len(train_dataset)} samples")
        
        # Step 5: Test data loader
        print("Step 5: Testing data loader...")
        train_loader = DataLoader(
            train_dataset,
            batch_size=2,  # Smaller batch size for debugging
            shuffle=True,
            num_workers=0,
            pin_memory=False  # Disable pin_memory for debugging
        )
        
        # Step 6: Test first batch
        print("Step 6: Testing first batch...")
        for batch_idx, (images, targets) in enumerate(train_loader):
            print(f"Batch {batch_idx}: images shape: {images.shape}, targets shape: {targets.shape}")
            
            # Test model forward pass with this batch
            try:
                predictions = model(images)
                print(f"✅ Model forward pass with batch successful, predictions shape: {predictions.shape}")
            except Exception as e:
                print(f"❌ Model forward pass failed: {e}")
                traceback.print_exc()
                return False
            
            break  # Only test first batch
        
        print("✅ All tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Debug failed: {e}")
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = debug_yolo_training()
    if success:
        print("\n🎉 Debug successful - YOLO-Style CNN should work!")
    else:
        print("\n⚠️ Debug failed - Check the error messages above")
