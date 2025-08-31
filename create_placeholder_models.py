#!/usr/bin/env python3
"""
Script to create placeholder model files for the UI
"""

import os
import sys
import numpy as np
import joblib
from pathlib import Path

# Add src to path
sys.path.append('src')

def create_hog_svm_placeholder():
    """Create a placeholder HOG+SVM model"""
    print("🔄 Creating HOG+SVM placeholder model...")
    
    try:
        from hog_svm import HOGSVMDetector
        
        # Create HOG+SVM detector
        hog_svm = HOGSVMDetector()
        
        # Create a simple SVM with dummy data to get the feature dimensions
        from sklearn.svm import SVC
        
        # Create dummy training data to get feature dimensions
        dummy_image = np.random.randint(0, 255, (128, 64), dtype=np.uint8)
        hog_features = hog_svm.hog.compute(dummy_image)
        feature_dim = len(hog_features.flatten())
        
        # Create a simple SVM with the correct feature dimensions
        dummy_X = np.random.rand(10, feature_dim)
        dummy_y = np.random.randint(0, 2, 10)
        
        svm = SVC(probability=True, random_state=42)
        svm.fit(dummy_X, dummy_y)
        
        # Replace the SVM in the detector
        hog_svm.svm = svm
        
        # Save the model
        os.makedirs("data/models", exist_ok=True)
        hog_svm.save_model("data/models/hog_svm_model.joblib")
        print("✅ HOG+SVM placeholder model created!")
        
    except Exception as e:
        print(f"❌ Error creating HOG+SVM placeholder: {str(e)}")

def create_cnn_placeholder():
    """Create a placeholder CNN model"""
    print("🔄 Creating CNN placeholder model...")
    
    try:
        # Create a CNN model structure that matches the actual PedestrianCNN
        import torch
        import torch.nn as nn
        
        class SimpleCNN(nn.Module):
            def __init__(self, num_classes=2, input_channels=3):
                super(SimpleCNN, self).__init__()
                
                # Convolutional layers - matching the actual architecture
                self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
                self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
                self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
                self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
                
                # Batch normalization layers
                self.bn1 = nn.BatchNorm2d(32)
                self.bn2 = nn.BatchNorm2d(64)
                self.bn3 = nn.BatchNorm2d(128)
                self.bn4 = nn.BatchNorm2d(256)
                
                # Pooling layer
                self.pool = nn.MaxPool2d(2, 2)
                
                # Dropout layers
                self.dropout1 = nn.Dropout(0.25)
                self.dropout2 = nn.Dropout(0.5)
                
                # Fully connected layers - matching the actual architecture
                self.fc1 = nn.Linear(256 * 4 * 8, 512)  # Assuming input size 64x128
                self.fc2 = nn.Linear(512, 128)
                self.fc3 = nn.Linear(128, num_classes)
                
                # Initialize weights
                self._initialize_weights()
            
            def _initialize_weights(self):
                """Initialize model weights"""
                for m in self.modules():
                    if isinstance(m, nn.Conv2d):
                        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                        if m.bias is not None:
                            nn.init.constant_(m.bias, 0)
                    elif isinstance(m, nn.BatchNorm2d):
                        nn.init.constant_(m.weight, 1)
                        nn.init.constant_(m.bias, 0)
                    elif isinstance(m, nn.Linear):
                        nn.init.normal_(m.weight, 0, 0.01)
                        nn.init.constant_(m.bias, 0)
            
            def forward(self, x):
                # Convolutional layers with ReLU activation and batch normalization
                x = self.pool(torch.relu(self.bn1(self.conv1(x))))
                x = self.dropout1(x)
                
                x = self.pool(torch.relu(self.bn2(self.conv2(x))))
                x = self.dropout1(x)
                
                x = self.pool(torch.relu(self.bn3(self.conv3(x))))
                x = self.dropout1(x)
                
                x = self.pool(torch.relu(self.bn4(self.conv4(x))))
                x = self.dropout1(x)
                
                # Flatten
                x = x.view(x.size(0), -1)
                
                # Fully connected layers
                x = torch.relu(self.fc1(x))
                x = self.dropout2(x)
                x = torch.relu(self.fc2(x))
                x = self.dropout2(x)
                x = self.fc3(x)
                
                return x
        
        # Create model and dummy state dict
        model = SimpleCNN()
        
        # Create training history
        training_history = {
            'train_loss': [0.5, 0.4, 0.3],
            'train_acc': [0.6, 0.7, 0.8],
            'val_loss': [0.6, 0.5, 0.4],
            'val_acc': [0.5, 0.6, 0.7],
            'best_val_acc': 0.7
        }
        
        # Save the model
        os.makedirs("data/models", exist_ok=True)
        torch.save({
            'model_state_dict': model.state_dict(),
            'model_type': 'custom',
            'training_history': training_history
        }, "data/models/cnn_model.pth")
        
        print("✅ CNN placeholder model created!")
        
    except Exception as e:
        print(f"❌ Error creating CNN placeholder: {str(e)}")

def create_yolo_placeholder():
    """Create a placeholder YOLO model"""
    print("🔄 Creating YOLO placeholder model...")
    
    try:
        import torch
        
        # Create YOLO model info
        model_info = {
            'model_type': 'yolo',
            'model_size': 'n',
            'pretrained': True,
            'classes': ['person'],
            'version': 'v5n'
        }
        
        # Save the model info
        os.makedirs("data/models", exist_ok=True)
        torch.save(model_info, "data/models/yolo_model.pt")
        
        print("✅ YOLO placeholder model created!")
        
    except Exception as e:
        print(f"❌ Error creating YOLO placeholder: {str(e)}")

def create_training_history_files():
    """Create placeholder training history files"""
    print("🔄 Creating training history files...")
    
    try:
        # CNN training history
        cnn_history = {
            'train_loss': [0.8, 0.6, 0.4, 0.3, 0.2],
            'train_acc': [0.5, 0.6, 0.7, 0.8, 0.85],
            'val_loss': [0.9, 0.7, 0.5, 0.4, 0.3],
            'val_acc': [0.4, 0.5, 0.6, 0.7, 0.75]
        }
        
        # HOG+SVM training history
        hog_history = {
            'train_loss': [0.7, 0.5, 0.3],
            'train_acc': [0.6, 0.7, 0.8],
            'val_loss': [0.8, 0.6, 0.4],
            'val_acc': [0.5, 0.6, 0.7]
        }
        
        # Save training histories
        os.makedirs("data/models", exist_ok=True)
        
        import json
        with open("data/models/cnn_training_history.json", 'w') as f:
            json.dump(cnn_history, f)
            
        with open("data/models/hog_svm_training_history.json", 'w') as f:
            json.dump(hog_history, f)
            
        print("✅ Training history files created!")
        
    except Exception as e:
        print(f"❌ Error creating training history: {str(e)}")

def main():
    """Main function"""
    print("🚀 Creating placeholder models for UI...")
    
    # Ensure data/models directory exists
    os.makedirs("data/models", exist_ok=True)
    
    # Create placeholder models
    create_hog_svm_placeholder()
    create_cnn_placeholder()
    create_yolo_placeholder()
    create_training_history_files()
    
    print("✅ All placeholder models created!")
    print("\n📝 Note:")
    print("- These are placeholder models for UI demonstration")
    print("- They will show demo detections but are not trained on real data")
    print("- For production use, train models with real pedestrian data")

if __name__ == "__main__":
    main()
