"""
Test script that exactly simulates the UI training process
"""

import sys
import os

def test_ui_training_exact():
    """Test the exact UI training process"""
    print("🧪 Testing exact UI training process...")
    
    try:
        # Step 1: Simulate UI import pattern
        print("Step 1: UI-style import...")
        import sys
        sys.path.append('.')
        from train_yolo_style_cnn import train_yolo_style_model
        print("✅ UI-style import successful")
        
        # Step 2: Simulate UI training call
        print("Step 2: UI-style training call...")
        detector = train_yolo_style_model()
        print("✅ UI-style training call successful")
        
        # Step 3: Check if model was saved
        model_path = "models/yolo_style_cnn_pedestrian.pth"
        if os.path.exists(model_path):
            print(f"✅ Model saved successfully to {model_path}")
            
            # Step 4: Test model loading (like UI does)
            print("Step 4: Testing model loading...")
            from src.yolo_style_cnn import YOLOStyleDetector
            loaded_detector = YOLOStyleDetector(model_path=model_path)
            print("✅ Model loading successful")
            
            return True
        else:
            print("❌ Model file not found")
            return False
            
    except Exception as e:
        print(f"❌ UI training test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("🚀 Testing Exact UI Training Process...")
    print("=" * 50)
    
    success = test_ui_training_exact()
    
    print("=" * 50)
    if success:
        print("🎉 UI training test successful!")
        print("The YOLO-Style CNN training should work in the UI.")
    else:
        print("⚠️ UI training test failed!")
        print("There's still an issue with the training process.")
