"""
Test Script to Simulate UI Training Process
"""

import sys
import os

# Add src to path
sys.path.append('src')

def simulate_ui_training():
    """Simulate the exact training process used in the UI"""
    print("🧪 Simulating UI training process...")
    
    try:
        # Simulate the exact import pattern used in UI
        import sys
        sys.path.append('.')
        from train_yolo_style_cnn import train_yolo_style_model
        
        print("✅ Import successful (same as UI)")
        
        # Simulate the training call (same as UI)
        print("🚀 Starting training (same as UI)...")
        detector = train_yolo_style_model()
        
        print("✅ Training completed successfully!")
        
        # Check if model was saved
        model_path = "models/yolo_style_cnn_pedestrian.pth"
        if os.path.exists(model_path):
            print(f"✅ Model saved to: {model_path}")
            
            # Test loading the trained model
            from src.yolo_style_cnn import YOLOStyleDetector
            loaded_detector = YOLOStyleDetector(model_path=model_path)
            print("✅ Trained model loaded successfully!")
            
            return True
        else:
            print("❌ Model file not found after training")
            return False
            
    except Exception as e:
        print(f"❌ UI training simulation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_model_detection():
    """Test if the trained model can perform detection"""
    print("🧪 Testing model detection...")
    
    try:
        from src.yolo_style_cnn import YOLOStyleDetector
        import numpy as np
        
        model_path = "models/yolo_style_cnn_pedestrian.pth"
        if os.path.exists(model_path):
            detector = YOLOStyleDetector(model_path=model_path)
            
            # Create a test image
            test_image = np.ones((480, 640, 3), dtype=np.uint8) * 128
            
            # Test detection
            detections = detector.detect_pedestrians(test_image, confidence_threshold=0.3)
            print(f"✅ Detection successful! Found {len(detections)} detections")
            return True
        else:
            print("ℹ️ No trained model found")
            return False
            
    except Exception as e:
        print(f"❌ Detection test failed: {e}")
        return False

if __name__ == "__main__":
    print("🚀 Starting UI Training Simulation...")
    print("=" * 50)
    
    # Run simulation
    training_success = simulate_ui_training()
    detection_success = test_model_detection()
    
    print("=" * 50)
    print("📊 Simulation Results:")
    print(f"Training Simulation: {'✅ PASS' if training_success else '❌ FAIL'}")
    print(f"Detection Test: {'✅ PASS' if detection_success else '❌ FAIL'}")
    
    if training_success:
        print("\n🎉 UI training simulation successful!")
        print("The YOLO-Style CNN training should work correctly in the UI.")
        print("\nTo use in UI:")
        print("1. Start the UI: python run_ui.py")
        print("2. Go to Training tab")
        print("3. Scroll to '🎯 YOLO-Style CNN Training'")
        print("4. Click '🚀 Start YOLO-Style CNN Training'")
    else:
        print("\n⚠️ UI training simulation failed")
        print("Please check the error messages above.")
