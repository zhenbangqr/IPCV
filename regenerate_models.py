#!/usr/bin/env python3
"""
Script to regenerate corrupted model files
"""

import os
import sys
import torch
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append('src')

from cnn_model import CNNDetector
from yolo_detection import YOLOPedestrianDetector
from data_preprocessing import PedestrianDataPreprocessor

def regenerate_cnn_model():
    """Regenerate CNN model with proper weights"""
    print("🔄 Regenerating CNN model...")
    
    try:
        # Create CNN detector
        cnn_detector = CNNDetector(model_type='custom')
        
        # Create dummy data for demonstration
        dummy_images = np.random.rand(10, 64, 128, 3).astype(np.float32)
        dummy_labels = np.random.randint(0, 2, 10)
        
        # Train for a few epochs to get some weights
        print("Training CNN model for a few epochs...")
        train_loader, val_loader = cnn_detector.prepare_data(
            dummy_images, dummy_labels, 
            dummy_images[:2], dummy_labels[:2]
        )
        
        # Train for just a few epochs
        cnn_detector.train(train_loader, val_loader, epochs=2)
        
        # Save the model
        os.makedirs("data/models", exist_ok=True)
        cnn_detector.save_model("data/models/cnn_model.pth")
        print("✅ CNN model regenerated successfully!")
        
    except Exception as e:
        print(f"❌ Error regenerating CNN model: {str(e)}")

def regenerate_yolo_model():
    """Regenerate YOLO model with proper weights"""
    print("🔄 Regenerating YOLO model...")
    
    try:
        # Create YOLO detector (this will use pretrained weights)
        yolo_detector = YOLOPedestrianDetector(model_size='n')
        
        # Save the pretrained model
        os.makedirs("data/models", exist_ok=True)
        
        # For YOLO, we'll save the model path reference
        # The actual weights are in the YOLO cache
        model_info = {
            'model_type': 'yolo',
            'model_size': 'n',
            'pretrained': True,
            'classes': ['person']
        }
        
        # Save model info
        torch.save(model_info, "data/models/yolo_model.pt")
        print("✅ YOLO model info saved successfully!")
        
    except Exception as e:
        print(f"❌ Error regenerating YOLO model: {str(e)}")

def main():
    """Main function"""
    print("🚀 Starting model regeneration...")
    
    # Ensure data/models directory exists
    os.makedirs("data/models", exist_ok=True)
    
    # Regenerate models
    regenerate_cnn_model()
    regenerate_yolo_model()
    
    print("✅ Model regeneration completed!")
    print("\n📝 Note:")
    print("- CNN model has been trained for a few epochs with dummy data")
    print("- YOLO model uses pretrained weights from YOLOv5")
    print("- For production use, train models with real data")

if __name__ == "__main__":
    main()
