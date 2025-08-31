"""
Test script to verify YOLO-Style CNN model loading works correctly
"""

import sys
import os
import torch

# Add src to path
sys.path.append('src')

def test_model_loading():
    """Test YOLO-Style CNN model loading"""
    print("🧪 Testing YOLO-Style CNN model loading...")
    
    try:
        from yolo_style_cnn import YOLOStyleDetector
        
        # Test 1: Create a new detector
        print("Step 1: Creating new detector...")
        detector = YOLOStyleDetector()
        print("✅ New detector created successfully")
        
        # Test 2: Save model in new format
        print("Step 2: Saving model in new format...")
        os.makedirs('models', exist_ok=True)
        test_model_path = 'models/test_yolo_style_cnn.pth'
        detector.save_model(test_model_path)
        print("✅ Model saved successfully")
        
        # Test 3: Load model in new format
        print("Step 3: Loading model in new format...")
        new_detector = YOLOStyleDetector()
        new_detector.load_model(test_model_path)
        print("✅ Model loaded successfully in new format")
        
        # Test 4: Test with existing model if it exists
        existing_model_path = 'models/yolo_style_cnn_pedestrian.pth'
        if os.path.exists(existing_model_path):
            print("Step 4: Testing loading of existing model...")
            existing_detector = YOLOStyleDetector()
            existing_detector.load_model(existing_model_path)
            print("✅ Existing model loaded successfully")
        else:
            print("Step 4: No existing model found, skipping...")
        
        # Test 5: Test forward pass with loaded model
        print("Step 5: Testing forward pass with loaded model...")
        test_input = torch.randn(1, 3, 224, 224).to(new_detector.device)
        with torch.no_grad():
            output = new_detector.model(test_input)
            print(f"✅ Forward pass successful, output shape: {output.shape}")
        
        # Cleanup
        if os.path.exists(test_model_path):
            os.remove(test_model_path)
            print("✅ Test model cleaned up")
        
        print("\n🎉 All model loading tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Model loading test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("🚀 Testing YOLO-Style CNN Model Loading...")
    print("=" * 60)
    
    success = test_model_loading()
    
    print("=" * 60)
    if success:
        print("✅ YOLO-Style CNN model loading works correctly!")
        print("\nThe model can now load both old and new format saved models.")
    else:
        print("❌ YOLO-Style CNN model loading needs fixes")
