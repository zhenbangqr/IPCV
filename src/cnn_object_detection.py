"""
CNN Object Detection Training
Train CNN models for multiple pedestrian detection with bounding box annotations
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
import os
import json
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

class PedestrianDetectionDataset(Dataset):
    """Dataset for training CNN with bounding box annotations"""
    
    def __init__(self, images_dir, annotations_file, transform=None, img_size=(224, 224)):
        self.images_dir = images_dir
        self.img_size = img_size
        self.transform = transform
        
        # Load annotations (format: image_path, [x1,y1,x2,y2,class_id], ...)
        self.annotations = self._load_annotations(annotations_file)
        
    def _load_annotations(self, annotations_file):
        """Load bounding box annotations"""
        annotations = []
        
        # Example annotation format:
        # {
        #   "image1.jpg": [[100, 50, 180, 250, 1], [300, 60, 380, 240, 1]],  # 2 pedestrians
        #   "image2.jpg": [[150, 100, 220, 260, 1]],  # 1 pedestrian
        #   "image3.jpg": []  # No pedestrians
        # }
        
        if os.path.exists(annotations_file):
            with open(annotations_file, 'r') as f:
                data = json.load(f)
                
            for image_name, bboxes in data.items():
                image_path = os.path.join(self.images_dir, image_name)
                if os.path.exists(image_path):
                    annotations.append({
                        'image_path': image_path,
                        'bboxes': bboxes  # List of [x1, y1, x2, y2, class_id]
                    })
        
        return annotations
    
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        annotation = self.annotations[idx]
        
        # Load image
        image = cv2.imread(annotation['image_path'])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Get bounding boxes
        bboxes = annotation['bboxes']
        
        # Create target tensor (simplified: just count pedestrians)
        num_pedestrians = len(bboxes)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        
        return image, num_pedestrians, bboxes

class MultiPedestrianCNN(nn.Module):
    """CNN model trained for multiple pedestrian detection"""
    
    def __init__(self, num_classes=2, backbone='efficientnet_b2'):
        super(MultiPedestrianCNN, self).__init__()
        
        # Use EfficientNet as backbone
        if backbone == 'efficientnet_b2':
            from torchvision.models import efficientnet_b2
            self.backbone = efficientnet_b2(weights='IMAGENET1K_V1')
            num_features = self.backbone.classifier[1].in_features
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Replace classifier for pedestrian counting
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)  # 0: no pedestrians, 1: has pedestrians
        )
        
        # Add regression head for pedestrian count
        self.count_head = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1)  # Predict number of pedestrians
        )
    
    def forward(self, x):
        # Extract features
        features = self.backbone.features(x)
        features = self.backbone.avgpool(features)
        features = torch.flatten(features, 1)
        
        # Classification output (pedestrian present or not)
        classification = self.backbone.classifier(features)
        
        # Regression output (number of pedestrians)
        count = self.count_head(features)
        
        return classification, count

class MultiPedestrianDetector:
    """Detector for multiple pedestrians using trained CNN"""
    
    def __init__(self, model_path=None, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = MultiPedestrianCNN()
        self.model.to(self.device)
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
    
    def train(self, train_loader, val_loader, epochs=50, learning_rate=0.001):
        """Train the multi-pedestrian detection model"""
        print("Training multi-pedestrian detection model...")
        
        # Loss functions
        classification_criterion = nn.CrossEntropyLoss()
        regression_criterion = nn.MSELoss()
        
        # Optimizer
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=0.01)
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10)
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            for batch_idx, (images, num_pedestrians, bboxes) in enumerate(train_loader):
                images = images.to(self.device)
                num_pedestrians = num_pedestrians.float().to(self.device)
                
                # Create classification targets (0: no pedestrians, 1: has pedestrians)
                classification_targets = (num_pedestrians > 0).long()
                
                optimizer.zero_grad()
                
                # Forward pass
                classification_output, count_output = self.model(images)
                
                # Calculate losses
                classification_loss = classification_criterion(classification_output, classification_targets)
                regression_loss = regression_criterion(count_output.squeeze(), num_pedestrians)
                
                # Combined loss
                total_loss = classification_loss + 0.1 * regression_loss
                
                # Backward pass
                total_loss.backward()
                optimizer.step()
                
                train_loss += total_loss.item()
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            correct = 0
            total = 0
            
            with torch.no_grad():
                for images, num_pedestrians, bboxes in val_loader:
                    images = images.to(self.device)
                    num_pedestrians = num_pedestrians.float().to(self.device)
                    classification_targets = (num_pedestrians > 0).long()
                    
                    classification_output, count_output = self.model(images)
                    
                    classification_loss = classification_criterion(classification_output, classification_targets)
                    regression_loss = regression_criterion(count_output.squeeze(), num_pedestrians)
                    total_loss = classification_loss + 0.1 * regression_loss
                    
                    val_loss += total_loss.item()
                    
                    _, predicted = classification_output.max(1)
                    total += classification_targets.size(0)
                    correct += predicted.eq(classification_targets).sum().item()
            
            # Update learning rate
            scheduler.step()
            
            print(f'Epoch {epoch+1}/{epochs}:')
            print(f'Train Loss: {train_loss/len(train_loader):.4f}')
            print(f'Val Loss: {val_loss/len(val_loader):.4f}')
            print(f'Val Accuracy: {100.*correct/total:.2f}%')
    
    def detect_pedestrians(self, image, confidence_threshold=0.5):
        """Detect multiple pedestrians in image"""
        self.model.eval()
        
        # Preprocess image
        transform = A.Compose([
            A.Resize(height=224, width=224),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        transformed = transform(image=image_rgb)
        image_tensor = transformed['image'].unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            classification_output, count_output = self.model(image_tensor)
            
            # Get predictions
            classification_probs = torch.softmax(classification_output, dim=1)
            pedestrian_prob = classification_probs[0][1].item()
            predicted_count = int(round(count_output[0].item()))
            
            # Create detections based on predicted count
            detections = []
            if pedestrian_prob > confidence_threshold and predicted_count > 0:
                # Simple approach: create bounding boxes based on predicted count
                h, w = image.shape[:2]
                
                for i in range(predicted_count):
                    # Create bounding boxes (simplified - in practice you'd use more sophisticated methods)
                    x1 = int(w * 0.1 + i * w * 0.3)
                    y1 = int(h * 0.2)
                    x2 = int(x1 + w * 0.25)
                    y2 = int(y1 + h * 0.6)
                    
                    detections.append({
                        'bbox': (x1, y1, x2, y2),
                        'confidence': pedestrian_prob,
                        'class': 'pedestrian'
                    })
        
        return detections
    
    def save_model(self, model_path):
        """Save the trained model"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_config': {
                'backbone': 'efficientnet_b2',
                'num_classes': 2
            }
        }, model_path)
        print(f"Model saved to {model_path}")
    
    def load_model(self, model_path):
        """Load a trained model"""
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Model loaded from {model_path}")

# Example usage
if __name__ == "__main__":
    # Create detector
    detector = MultiPedestrianDetector()
    
    # Example training (you would need to prepare your dataset)
    print("Multi-pedestrian detection model created!")
    print("To train this model, you need:")
    print("1. Images with pedestrians")
    print("2. Bounding box annotations")
    print("3. Training script with your dataset")
