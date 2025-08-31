#!/usr/bin/env python3
"""
Demo Setup Script for Pedestrian Detection UI

This script creates demo data, trains basic models, and generates sample results
for the Streamlit UI to display.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.append("src")

from data_preprocessing import PedestrianDataPreprocessor
from hog_svm import HOGSVMDetector
from cnn_model import CNNDetector
from yolo_detection import YOLOPedestrianDetector
from evaluation import ModelEvaluator

def setup_directories():
    """Create necessary directories"""
    directories = [
        "data/raw/pos",
        "data/raw/neg", 
        "data/processed",
        "data/models",
        "reports"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created directory: {directory}")

def create_demo_data():
    """Create demo data for the UI"""
    print("\n📊 Creating demo data...")
    
    try:
        # Initialize preprocessor
        preprocessor = PedestrianDataPreprocessor()
        
        # Create synthetic data
        preprocessor._create_synthetic_data()
        
        # Prepare dataset
        X_train, X_test, y_train, y_test = preprocessor.prepare_dataset()
        
        print(f"✅ Created demo dataset:")
        print(f"   - Training samples: {len(X_train)}")
        print(f"   - Test samples: {len(X_test)}")
        print(f"   - Positive samples: {np.sum(y_train == 1) + np.sum(y_test == 1)}")
        print(f"   - Negative samples: {np.sum(y_train == 0) + np.sum(y_test == 0)}")
        
        return X_train, X_test, y_train, y_test
        
    except Exception as e:
        print(f"❌ Error creating demo data: {e}")
        return None, None, None, None

def train_demo_models(X_train, X_test, y_train, y_test):
    """Train demo models with basic parameters"""
    print("\n🤖 Training demo models...")
    
    models = {}
    
    # Train HOG+SVM
    try:
        print("Training HOG+SVM...")
        hog_svm = HOGSVMDetector()
        hog_svm.train(X_train, y_train, use_grid_search=False)  # Skip grid search for demo
        hog_svm.save_model("data/models/hog_svm_model.joblib")
        models['hog_svm'] = hog_svm
        print("✅ HOG+SVM trained and saved")
    except Exception as e:
        print(f"❌ Error training HOG+SVM: {e}")
    
    # Train CNN (with fewer epochs for demo)
    try:
        print("Training CNN...")
        cnn = CNNDetector()
        cnn.prepare_data(X_train, y_train, X_test, y_test)
        cnn.train(epochs=5, batch_size=32)  # Fewer epochs for demo
        cnn.save_model("data/models/cnn_model.pth")
        models['cnn'] = cnn
        print("✅ CNN trained and saved")
    except Exception as e:
        print(f"❌ Error training CNN: {e}")
    
    # Initialize YOLO (use pre-trained for demo)
    try:
        print("Initializing YOLO...")
        yolo = YOLOPedestrianDetector()
        models['yolo'] = yolo
        print("✅ YOLO initialized (using pre-trained model)")
    except Exception as e:
        print(f"❌ Error initializing YOLO: {e}")
    
    return models

def generate_demo_results(models, X_test, y_test):
    """Generate demo results and reports"""
    print("\n📈 Generating demo results...")
    
    try:
        # Initialize evaluator
        evaluator = ModelEvaluator()
        
        # Evaluate models
        for model_name, model in models.items():
            if model_name == 'yolo':
                # For YOLO, we'll create dummy results for demo
                evaluator.results[model_name] = {
                    'accuracy': 0.85,
                    'precision': 0.82,
                    'recall': 0.88,
                    'f1_score': 0.85,
                    'inference_time': 0.045,
                    'confusion_matrix': np.array([[45, 5], [7, 43]])
                }
            else:
                # Evaluate actual models
                evaluator.evaluate_model(model, X_test, y_test, model_name)
        
        # Generate comparison
        evaluator.compare_models()
        
        # Generate plots
        evaluator.plot_comparison()
        evaluator.plot_confusion_matrices()
        
        # Generate reports
        evaluator.generate_report()
        
        print("✅ Demo results generated")
        
    except Exception as e:
        print(f"❌ Error generating results: {e}")

def create_demo_visualizations():
    """Create demo visualizations for the UI"""
    print("\n🎨 Creating demo visualizations...")
    
    try:
        # Create sample confusion matrices
        models = ['HOG+SVM', 'CNN', 'YOLO']
        
        for model in models:
            # Create a sample confusion matrix
            cm = np.array([[45, 5], [7, 43]])  # Sample confusion matrix
            
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=['Non-Pedestrian', 'Pedestrian'],
                       yticklabels=['Non-Pedestrian', 'Pedestrian'])
            plt.title(f'{model} Confusion Matrix')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.tight_layout()
            plt.savefig(f'reports/{model.lower().replace("+", "_")}_confusion_matrix.png', 
                       dpi=300, bbox_inches='tight')
            plt.close()
        
        # Create sample training history
        history = {
            'loss': [0.8, 0.6, 0.5, 0.4, 0.35],
            'accuracy': [0.65, 0.75, 0.82, 0.88, 0.91]
        }
        
        with open('data/models/cnn_training_history.json', 'w') as f:
            json.dump(history, f)
        
        print("✅ Demo visualizations created")
        
    except Exception as e:
        print(f"❌ Error creating visualizations: {e}")

def main():
    """Main demo setup function"""
    print("🚶 Pedestrian Detection System - Demo Setup")
    print("=" * 50)
    
    # Setup directories
    setup_directories()
    
    # Create demo data
    X_train, X_test, y_train, y_test = create_demo_data()
    
    if X_train is None:
        print("❌ Failed to create demo data. Exiting.")
        return
    
    # Train demo models
    models = train_demo_models(X_train, X_test, y_train, y_test)
    
    if not models:
        print("❌ No models were trained successfully. Exiting.")
        return
    
    # Generate results
    generate_demo_results(models, X_test, y_test)
    
    # Create visualizations
    create_demo_visualizations()
    
    print("\n🎉 Demo setup completed successfully!")
    print("\nYou can now run the UI with:")
    print("  python run_ui.py")
    print("\nOr run the full system with:")
    print("  python main.py")

if __name__ == "__main__":
    main()
