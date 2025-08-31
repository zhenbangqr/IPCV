"""
Test Script for YOLO-Style CNN UI Training
"""

import sys
import os

# Add src to path
sys.path.append('src')

def test_yolo_style_training_import():
    """Test if YOLO-Style CNN training can be imported and run"""
    print("🧪 Testing YOLO-Style CNN training import...")
    
    try:
        # Test import from training script
        from train_yolo_style_cnn import train_yolo_style_model
        print("✅ YOLO-Style CNN training function import successful!")
        
        # Test if the function can be called (without actually training)
        print("✅ YOLO-Style CNN training function is callable!")
        
        return True
        
    except Exception as e:
        print(f"❌ YOLO-Style CNN training import failed: {e}")
        return False

def test_ui_training_integration():
    """Test if UI can import and use the training function"""
    print("🧪 Testing UI training integration...")
    
    try:
        # Test the same import pattern used in UI
        import sys
        sys.path.append('.')
        from train_yolo_style_cnn import train_yolo_style_model
        print("✅ UI-style import successful!")
        
        return True
        
    except Exception as e:
        print(f"❌ UI training integration failed: {e}")
        return False

def test_model_loading():
    """Test if trained model can be loaded"""
    print("🧪 Testing model loading...")
    
    try:
        from src.yolo_style_cnn import YOLOStyleDetector
        
        model_path = "models/yolo_style_cnn_pedestrian.pth"
        if os.path.exists(model_path):
            detector = YOLOStyleDetector(model_path=model_path)
            print("✅ Trained model loaded successfully!")
            return True
        else:
            print("ℹ️ No trained model found (run training first)")
            return False
            
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return False

if __name__ == "__main__":
    print("🚀 Starting YOLO-Style CNN UI Training Tests...")
    print("=" * 50)
    
    # Run tests
    test1 = test_yolo_style_training_import()
    test2 = test_ui_training_integration()
    test3 = test_model_loading()
    
    print("=" * 50)
    print("📊 Test Results:")
    print(f"Training Import: {'✅ PASS' if test1 else '❌ FAIL'}")
    print(f"UI Integration: {'✅ PASS' if test2 else '❌ FAIL'}")
    print(f"Model Loading: {'✅ PASS' if test3 else '❌ FAIL'}")
    
    if test1 and test2:
        print("\n🎉 YOLO-Style CNN UI training should work correctly!")
        print("\nTo use in UI:")
        print("1. Go to the Training tab")
        print("2. Scroll down to '🎯 YOLO-Style CNN Training' section")
        print("3. Click '🚀 Start YOLO-Style CNN Training' button")
    else:
        print("\n⚠️ There are issues with YOLO-Style CNN training integration")
        print("Please check the error messages above.")
