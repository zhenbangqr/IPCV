#!/usr/bin/env python3
"""
Pedestrian Detection System - UI Launcher

This script launches the Streamlit web interface for the pedestrian detection system.
"""

import os
import sys
import subprocess
from pathlib import Path

def check_dependencies():
    """Check if required dependencies are installed"""
    try:
        import streamlit
        import plotly
        print("✅ All UI dependencies are installed")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please install dependencies with: pip install -r requirements.txt")
        return False

def check_models():
    """Check if trained models exist"""
    models_dir = Path("data/models")
    models_found = []
    
    if (models_dir / "hog_svm_model.joblib").exists():
        models_found.append("HOG+SVM")
    if (models_dir / "cnn_model.pth").exists():
        models_found.append("CNN")
    if (models_dir / "yolo_model.pt").exists():
        models_found.append("YOLO")
        
    if models_found:
        print(f"✅ Found trained models: {', '.join(models_found)}")
    else:
        print("⚠️ No trained models found. The UI will use pre-trained models where available.")
        print("Run 'python main.py' to train models first.")
        
    return len(models_found) > 0

def main():
    """Main launcher function"""
    print("🚶 Pedestrian Detection System - UI Launcher")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
        
    # Check models
    check_models()
    
    # Get the path to the UI app
    ui_app_path = Path("src/ui_app.py")
    
    if not ui_app_path.exists():
        print(f"❌ UI app not found at {ui_app_path}")
        sys.exit(1)
        
    print("\n🚀 Starting Streamlit UI...")
    print("The web interface will open in your browser.")
    print("Press Ctrl+C to stop the server.")
    print("=" * 50)
    
    try:
        # Launch Streamlit
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(ui_app_path),
            "--server.port", "8501",
            "--server.address", "localhost",
            "--browser.gatherUsageStats", "false"
        ])
    except KeyboardInterrupt:
        print("\n👋 UI server stopped.")
    except Exception as e:
        print(f"❌ Error starting UI: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
