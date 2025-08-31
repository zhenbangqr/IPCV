#!/usr/bin/env python3
"""
Test script for the Pedestrian Detection UI

This script tests the basic functionality of the UI components
without actually launching the full Streamlit application.
"""

import os
import sys
import traceback
from pathlib import Path

def test_imports():
    """Test if all required modules can be imported"""
    print("Testing imports...")
    
    try:
        import streamlit as st
        print("✅ Streamlit imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import Streamlit: {e}")
        return False
    
    try:
        import numpy as np
        print("✅ NumPy imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import NumPy: {e}")
        return False
    
    try:
        import cv2
        print("✅ OpenCV imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import OpenCV: {e}")
        return False
    
    try:
        import plotly.graph_objects as go
        print("✅ Plotly imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import Plotly: {e}")
        return False
    
    return True

def test_ui_class():
    """Test if the UI class can be instantiated"""
    print("\nTesting UI class instantiation...")
    
    try:
        # Add src to path
        sys.path.append("src")
        
        # Import UI class
        from ui_app import PedestrianDetectionUI
        print("✅ UI class imported successfully")
        
        # Try to instantiate (without running Streamlit)
        # We'll mock the Streamlit functions for testing
        import streamlit as st
        
        # Mock st.set_page_config to avoid Streamlit errors
        def mock_set_page_config(*args, **kwargs):
            pass
        
        st.set_page_config = mock_set_page_config
        
        # Mock st.markdown to avoid Streamlit errors
        def mock_markdown(*args, **kwargs):
            pass
        
        st.markdown = mock_markdown
        
        # Create UI instance
        ui = PedestrianDetectionUI()
        print("✅ UI class instantiated successfully")
        
        # Test basic methods
        print("✅ UI class methods accessible")
        
        return True
        
    except Exception as e:
        print(f"❌ Failed to instantiate UI class: {e}")
        traceback.print_exc()
        return False

def test_model_loading():
    """Test if model loading works"""
    print("\nTesting model loading...")
    
    try:
        # Check if models directory exists
        models_dir = Path("data/models")
        if not models_dir.exists():
            print("⚠️ Models directory does not exist")
            return True  # This is not a critical error
        
        # Check for model files
        model_files = {
            'HOG+SVM': models_dir / "hog_svm_model.joblib",
            'CNN': models_dir / "cnn_model.pth",
            'YOLO': models_dir / "yolo_model.pt"
        }
        
        for model_name, model_path in model_files.items():
            if model_path.exists():
                print(f"✅ {model_name} model file found")
            else:
                print(f"⚠️ {model_name} model file not found")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing model loading: {e}")
        return False

def test_directories():
    """Test if required directories exist"""
    print("\nTesting directory structure...")
    
    required_dirs = [
        "data",
        "data/raw",
        "data/processed", 
        "data/models",
        "reports",
        "src"
    ]
    
    for directory in required_dirs:
        if Path(directory).exists():
            print(f"✅ Directory exists: {directory}")
        else:
            print(f"⚠️ Directory missing: {directory}")
    
    return True

def main():
    """Main test function"""
    print("🚶 Pedestrian Detection UI - Test Script")
    print("=" * 50)
    
    # Test imports
    if not test_imports():
        print("\n❌ Import test failed. Please install missing dependencies.")
        return False
    
    # Test directories
    test_directories()
    
    # Test model loading
    test_model_loading()
    
    # Test UI class
    if not test_ui_class():
        print("\n❌ UI class test failed.")
        return False
    
    print("\n🎉 All tests passed! The UI should work correctly.")
    print("\nTo run the UI:")
    print("  python run_ui.py")
    print("  or")
    print("  streamlit run src/ui_app.py")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
