"""
Test Script for YOLO-Style CNN Integration
"""

import os
import sys
import numpy as np
import cv2

# Add src to path
sys.path.append('src')

def test_yolo_style_import():
    """Test if YOLO-Style CNN can be imported"""
    print("🧪 Testing YOLO-Style CNN import...")
    
    try:
        from yolo_style_cnn import YOLOStyleCNN, YOLOStyleDetector, YOLOStyleLoss
        print("✅ YOLO-Style CNN import successful!")
        return True
    except ImportError as e:
        print(f"❌ YOLO-Style CNN import failed: {e}")
        return False

def test_model_creation():
    """Test if YOLO-Style CNN model can be created"""
    print("🧪 Testing YOLO-Style CNN model creation...")
    
    try:
        from yolo_style_cnn import YOLOStyleCNN
        
        # Create model
        model = YOLOStyleCNN()
        print("✅ YOLO-Style CNN model creation successful!")
        
        # Test forward pass
        dummy_input = np.random.randn(1, 3, 224, 224).astype(np.float32)
        import torch
        dummy_tensor = torch.FloatTensor(dummy_input)
        
        with torch.no_grad():
            output = model(dummy_tensor)
            print(f"✅ Forward pass successful! Output shape: {output.shape}")
        
        return True
    except Exception as e:
        print(f"❌ YOLO-Style CNN model creation failed: {e}")
        return False

def test_detector_creation():
    """Test if YOLO-Style detector can be created"""
    print("🧪 Testing YOLO-Style detector creation...")
    
    try:
        from yolo_style_cnn import YOLOStyleDetector
        
        # Create detector
        detector = YOLOStyleDetector()
        print("✅ YOLO-Style detector creation successful!")
        
        return True
    except Exception as e:
        print(f"❌ YOLO-Style detector creation failed: {e}")
        return False

def test_sample_data_creation():
    """Test if sample data can be created"""
    print("🧪 Testing sample data creation...")
    
    try:
        from train_yolo_style_cnn import create_sample_annotations, create_sample_images
        
        # Create sample data
        create_sample_annotations()
        create_sample_images()
        
        # Check if files exist
        if os.path.exists('data/annotations.json') and os.path.exists('data/images/'):
            print("✅ Sample data creation successful!")
            return True
        else:
            print("❌ Sample data files not found!")
            return False
            
    except Exception as e:
        print(f"❌ Sample data creation failed: {e}")
        return False

def test_detection_on_sample_image():
    """Test detection on a sample image"""
    print("🧪 Testing detection on sample image...")
    
    try:
        from yolo_style_cnn import YOLOStyleDetector
        
        # Create detector
        detector = YOLOStyleDetector()
        
        # Create a simple test image
        test_img = np.ones((480, 640, 3), dtype=np.uint8) * 128
        cv2.rectangle(test_img, (100, 100), (180, 260), (255, 0, 0), -1)  # Add a "pedestrian"
        cv2.rectangle(test_img, (300, 120), (380, 280), (0, 255, 0), -1)  # Add another "pedestrian"
        
        # Run detection
        detections = detector.detect_pedestrians(
            test_img,
            confidence_threshold=0.1,  # Low threshold for testing
            iou_threshold=0.3
        )
        
        print(f"✅ Detection successful! Found {len(detections)} detections")
        
        return True
    except Exception as e:
        print(f"❌ Detection test failed: {e}")
        return False

def test_ui_integration():
    """Test if UI can import YOLO-Style CNN"""
    print("🧪 Testing UI integration...")
    
    try:
        # Test if UI can import the YOLO-Style CNN
        import sys
        sys.path.append('src')
        
        # Try to import the UI module
        from ui_app import PedestrianDetectionUI
        
        # Create UI instance
        ui = PedestrianDetectionUI()
        print("✅ UI integration successful!")
        
        return True
    except Exception as e:
        print(f"❌ UI integration failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 Starting YOLO-Style CNN Integration Tests...")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_yolo_style_import),
        ("Model Creation Test", test_model_creation),
        ("Detector Creation Test", test_detector_creation),
        ("Sample Data Creation Test", test_sample_data_creation),
        ("Detection Test", test_detection_on_sample_image),
        ("UI Integration Test", test_ui_integration)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n📋 Running {test_name}...")
        if test_func():
            passed += 1
        print("-" * 30)
    
    print(f"\n📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! YOLO-Style CNN integration is working correctly.")
        print("\n📝 Next steps:")
        print("1. Run: python train_yolo_style_cnn.py")
        print("2. Start UI: streamlit run src/ui_app.py")
        print("3. Go to Training tab and train YOLO-Style CNN")
        print("4. Go to Detection tab and test the model")
    else:
        print("⚠️ Some tests failed. Please check the error messages above.")
        print("\n🔧 Troubleshooting:")
        print("1. Ensure all dependencies are installed")
        print("2. Check if PyTorch and torchvision are properly installed")
        print("3. Verify the file structure is correct")

if __name__ == "__main__":
    main()
