#!/usr/bin/env python3
"""
Generate Sample Evaluation Data
Creates sample evaluation files for demonstration of the training history and performance analysis features.
"""

import json
import os
import numpy as np
import time

def create_sample_evaluation_data():
    """Create sample evaluation data for all models"""
    
    # Create reports directory
    os.makedirs('reports', exist_ok=True)
    
    # Sample HOG+SVM evaluation data
    hog_svm_evaluation = {
        'accuracy': 0.78,
        'precision': 0.75,
        'recall': 0.82,
        'f1_score': 0.78,
        'inference_time': 45.2,
        'training_time': 180.5,  # seconds
        'model_size_mb': 0.1,
        'confusion_matrix': [[78, 22], [18, 82]],
        'classification_report': {
            '0': {'precision': 0.81, 'recall': 0.78, 'f1-score': 0.79},
            '1': {'precision': 0.75, 'recall': 0.82, 'f1-score': 0.78}
        },
        'training_date': time.strftime('%Y-%m-%d %H:%M:%S'),
        'dataset_size': 1200
    }
    
    # Sample CNN evaluation data
    cnn_evaluation = {
        'accuracy': 0.87,
        'precision': 0.85,
        'recall': 0.89,
        'f1_score': 0.87,
        'inference_time': 12.8,
        'training_time': 420.3,  # seconds
        'model_size_mb': 2.5,
        'confusion_matrix': [[87, 13], [11, 89]],
        'classification_report': {
            '0': {'precision': 0.89, 'recall': 0.87, 'f1-score': 0.88},
            '1': {'precision': 0.85, 'recall': 0.89, 'f1-score': 0.87}
        },
        'training_date': time.strftime('%Y-%m-%d %H:%M:%S'),
        'dataset_size': 1200,
        'training_history': {
            'loss': [0.8, 0.6, 0.45, 0.35, 0.28, 0.22, 0.18, 0.15, 0.12, 0.10],
            'accuracy': [0.65, 0.72, 0.78, 0.82, 0.85, 0.87, 0.88, 0.89, 0.90, 0.91],
            'val_loss': [0.85, 0.65, 0.50, 0.40, 0.32, 0.25, 0.20, 0.17, 0.14, 0.12],
            'val_accuracy': [0.62, 0.70, 0.76, 0.80, 0.83, 0.85, 0.86, 0.87, 0.88, 0.89]
        }
    }
    
    # Sample YOLO evaluation data
    yolo_evaluation = {
        'accuracy': 0.85,
        'precision': 0.82,
        'recall': 0.88,
        'f1_score': 0.85,
        'inference_time': 25.0,
        'training_time': 0,  # Pre-trained
        'model_size_mb': 14.0,
        'confusion_matrix': [[85, 15], [12, 88]],
        'classification_report': {
            '0': {'precision': 0.88, 'recall': 0.85, 'f1-score': 0.86},
            '1': {'precision': 0.82, 'recall': 0.88, 'f1-score': 0.85}
        },
        'training_date': 'Pre-trained',
        'dataset_size': 0
    }
    
    # Save evaluation files
    with open('reports/hog_svm_evaluation.json', 'w') as f:
        json.dump(hog_svm_evaluation, f, indent=2)
    
    with open('reports/cnn_evaluation.json', 'w') as f:
        json.dump(cnn_evaluation, f, indent=2)
    
    with open('reports/yolo_evaluation.json', 'w') as f:
        json.dump(yolo_evaluation, f, indent=2)
    
    # Create model comparison data
    comparison_data = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'models': [
            {
                'model_name': 'HOG+SVM',
                'accuracy': 0.78,
                'precision': 0.75,
                'recall': 0.82,
                'f1_score': 0.78,
                'inference_time': 45.2,
                'training_time': 180.5,
                'model_size_mb': 0.1,
                'training_date': time.strftime('%Y-%m-%d %H:%M:%S')
            },
            {
                'model_name': 'CNN',
                'accuracy': 0.87,
                'precision': 0.85,
                'recall': 0.89,
                'f1_score': 0.87,
                'inference_time': 12.8,
                'training_time': 420.3,
                'model_size_mb': 2.5,
                'training_date': time.strftime('%Y-%m-%d %H:%M:%S')
            },
            {
                'model_name': 'YOLO',
                'accuracy': 0.85,
                'precision': 0.82,
                'recall': 0.88,
                'f1_score': 0.85,
                'inference_time': 25.0,
                'training_time': 0,
                'model_size_mb': 14.0,
                'training_date': 'Pre-trained'
            }
        ]
    }
    
    with open('reports/model_comparison.json', 'w') as f:
        json.dump(comparison_data, f, indent=2)
    
    # Create sample training history files
    os.makedirs('data/models', exist_ok=True)
    
    # HOG+SVM training history (simplified)
    hog_svm_history = {
        'loss': [0.9, 0.7, 0.5, 0.35, 0.25],
        'accuracy': [0.60, 0.68, 0.72, 0.75, 0.78]
    }
    
    with open('data/models/hog_svm_training_history.json', 'w') as f:
        json.dump(hog_svm_history, f, indent=2)
    
    # CNN training history (detailed)
    cnn_history = {
        'loss': [0.8, 0.6, 0.45, 0.35, 0.28, 0.22, 0.18, 0.15, 0.12, 0.10],
        'accuracy': [0.65, 0.72, 0.78, 0.82, 0.85, 0.87, 0.88, 0.89, 0.90, 0.91],
        'val_loss': [0.85, 0.65, 0.50, 0.40, 0.32, 0.25, 0.20, 0.17, 0.14, 0.12],
        'val_accuracy': [0.62, 0.70, 0.76, 0.80, 0.83, 0.85, 0.86, 0.87, 0.88, 0.89]
    }
    
    with open('data/models/cnn_training_history.json', 'w') as f:
        json.dump(cnn_history, f, indent=2)
    
    print("✅ Sample evaluation data generated successfully!")
    print("📁 Files created:")
    print("   - reports/hog_svm_evaluation.json")
    print("   - reports/cnn_evaluation.json")
    print("   - reports/yolo_evaluation.json")
    print("   - reports/model_comparison.json")
    print("   - data/models/hog_svm_training_history.json")
    print("   - data/models/cnn_training_history.json")
    print("\n🚀 You can now run the UI to see the training history and performance analysis!")

if __name__ == "__main__":
    create_sample_evaluation_data()
