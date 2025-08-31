"""
Training Script for YOLO-Style CNN Multiple Pedestrian Detection
"""

import os
import sys
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
import cv2
from PIL import Image

# Add src to path
sys.path.append('src')

from yolo_style_cnn import YOLOStyleCNN, YOLOStyleDataset, YOLOStyleDetector, YOLOStyleLoss

def create_sample_annotations():
    """Create sample annotations for training"""
    # This is a sample - you would replace this with your actual dataset
    sample_annotations = {
        "sample1.jpg": [[100, 50, 180, 250, 1], [300, 60, 380, 240, 1]],  # 2 pedestrians
        "sample2.jpg": [[150, 100, 220, 260, 1]],  # 1 pedestrian
        "sample3.jpg": [],  # No pedestrians
        "sample4.jpg": [[80, 80, 160, 200, 1], [200, 90, 280, 210, 1], [320, 70, 400, 190, 1]]  # 3 pedestrians
    }
    
    # Save to file
    with open('data/annotations.json', 'w') as f:
        json.dump(sample_annotations, f, indent=2)
    
    print("Sample annotations created at data/annotations.json")
    return sample_annotations

def create_sample_images():
    """Create sample images for training"""
    os.makedirs('data/images', exist_ok=True)
    
    # Create sample images with different numbers of pedestrians
    sample_images = {
        "sample1.jpg": 2,  # 2 pedestrians
        "sample2.jpg": 1,  # 1 pedestrian
        "sample3.jpg": 0,  # No pedestrians
        "sample4.jpg": 3   # 3 pedestrians
    }
    
    for img_name, num_pedestrians in sample_images.items():
        # Create a simple image (in practice, you'd use real images)
        img = np.ones((480, 640, 3), dtype=np.uint8) * 128  # Gray background
        
        # Add some "pedestrian-like" rectangles
        if num_pedestrians > 0:
            colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]  # Red, Green, Blue
            for i in range(num_pedestrians):
                x = 100 + i * 150
                y = 100 + i * 20
                cv2.rectangle(img, (x, y), (x + 80, y + 160), colors[i % 3], -1)
        
        # Save image
        cv2.imwrite(f'data/images/{img_name}', img)
    
    print("Sample images created in data/images/")

def setup_data_transforms():
    """Setup data augmentation transforms"""
    train_transform = A.Compose([
        A.Resize(height=224, width=224),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.1),
        A.RandomRotate90(p=0.3),
        A.Rotate(limit=15, p=0.3),
        A.MotionBlur(blur_limit=3, p=0.2),
        A.MedianBlur(blur_limit=3, p=0.2),
        A.Blur(blur_limit=3, p=0.2),
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        A.GaussNoise(p=0.3),
        A.ISONoise(p=0.3),
        A.MultiplicativeNoise(p=0.3),
        A.ElasticTransform(p=0.2),
        A.GridDistortion(p=0.2),
        A.OpticalDistortion(p=0.2),
        A.CoarseDropout(p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    val_transform = A.Compose([
        A.Resize(height=224, width=224),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    return train_transform, val_transform

def train_yolo_style_model():
    """Train the YOLO-style CNN model"""
    print("🚀 Starting YOLO-Style CNN Training...")
    
    # Create sample data if it doesn't exist
    if not os.path.exists('data/annotations.json'):
        print("Creating sample data...")
        create_sample_annotations()
        create_sample_images()
    
    # Setup transforms
    train_transform, val_transform = setup_data_transforms()
    
    # Create datasets
    train_dataset = YOLOStyleDataset(
        images_dir='data/images',
        annotations_file='data/annotations.json',
        grid_size=7,
        transform=train_transform
    )
    
    val_dataset = YOLOStyleDataset(
        images_dir='data/images',
        annotations_file='data/annotations.json',
        grid_size=7,
        transform=val_transform
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0,  # Set to 0 to avoid pickling issues
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    # Create detector and train
    detector = YOLOStyleDetector()
    
    # Train the model
    detector.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=20,  # Reduced for demo
        learning_rate=0.001
    )
    
    # Save the trained model
    os.makedirs('models', exist_ok=True)
    model_path = 'models/yolo_style_cnn_pedestrian.pth'
    detector.save_model(model_path)
    
    print(f"✅ Training completed! Model saved to {model_path}")
    return detector

def test_model(detector):
    """Test the trained model"""
    print("🧪 Testing the trained model...")
    
    # Create a test image
    test_img = np.ones((480, 640, 3), dtype=np.uint8) * 128
    cv2.rectangle(test_img, (100, 100), (180, 260), (255, 0, 0), -1)  # Add a "pedestrian"
    cv2.rectangle(test_img, (300, 120), (380, 280), (0, 255, 0), -1)  # Add another "pedestrian"
    
    # Detect pedestrians
    detections = detector.detect_pedestrians(
        test_img,
        confidence_threshold=0.3,
        iou_threshold=0.3
    )
    
    print(f"Detected {len(detections)} pedestrians:")
    for i, detection in enumerate(detections):
        bbox = detection['bbox']
        confidence = detection['confidence']
        print(f"  Pedestrian {i+1}: bbox={bbox}, confidence={confidence:.3f}")
    
    return detections

if __name__ == "__main__":
    # Train the model
    detector = train_yolo_style_model()
    
    # Test the model
    test_model(detector)
    
    print("🎉 YOLO-Style CNN training and testing completed!")
