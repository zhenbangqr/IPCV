"""
Sliding Window Training for CNN
Train CNN models specifically for sliding window pedestrian detection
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

class SlidingWindowDataset(Dataset):
    """Dataset for training CNN with sliding window approach"""
    
    def __init__(self, images_dir, annotations_file, window_size=(224, 224), stride=32, transform=None):
        self.images_dir = images_dir
        self.window_size = window_size
        self.stride = stride
        self.transform = transform
        
        # Load annotations and create sliding window samples
        self.samples = self._create_sliding_window_samples(annotations_file)
        
    def _create_sliding_window_samples(self, annotations_file):
        """Create training samples from sliding windows"""
        samples = []
        
        # Load annotations
        if os.path.exists(annotations_file):
            with open(annotations_file, 'r') as f:
                annotations = json.load(f)
            
            for image_name, bboxes in annotations.items():
                image_path = os.path.join(self.images_dir, image_name)
                if not os.path.exists(image_path):
                    continue
                
                # Load image
                image = cv2.imread(image_path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                h, w = image.shape[:2]
                
                # Create sliding windows
                window_w, window_h = self.window_size
                
                for y in range(0, h - window_h + 1, self.stride):
                    for x in range(0, w - window_w + 1, self.stride):
                        # Extract window
                        window = image[y:y + window_h, x:x + window_w]
                        
                        # Check if this window contains any pedestrians
                        contains_pedestrian = self._window_contains_pedestrian(
                            x, y, window_w, window_h, bboxes
                        )
                        
                        # Create sample
                        samples.append({
                            'image': window,
                            'label': 1 if contains_pedestrian else 0,
                            'bbox': (x, y, x + window_w, y + window_h)
                        })
        
        return samples
    
    def _window_contains_pedestrian(self, x, y, w, h, bboxes):
        """Check if a window contains any pedestrians"""
        window_bbox = [x, y, x + w, y + h]
        
        for bbox in bboxes:
            # bbox format: [x1, y1, x2, y2, class_id]
            pedestrian_bbox = bbox[:4]
            
            # Check if pedestrian bbox overlaps with window
            if self._calculate_iou(window_bbox, pedestrian_bbox) > 0.3:
                return True
        
        return False
    
    def _calculate_iou(self, bbox1, bbox2):
        """Calculate IoU between two bounding boxes"""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Calculate intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Calculate union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        image = sample['image']
        label = sample['label']
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        
        return image, label

class SlidingWindowCNN(nn.Module):
    """CNN model trained specifically for sliding window detection"""
    
    def __init__(self, num_classes=2, backbone='efficientnet_b2'):
        super(SlidingWindowCNN, self).__init__()
        
        # Use EfficientNet as backbone
        if backbone == 'efficientnet_b2':
            from torchvision.models import efficientnet_b2
            self.backbone = efficientnet_b2(weights='IMAGENET1K_V1')
            num_features = self.backbone.classifier[1].in_features
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Replace classifier for sliding window classification
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(num_features, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            
            nn.Dropout(p=0.3),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            
            nn.Dropout(p=0.2),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

class SlidingWindowDetector:
    """Detector trained specifically for sliding window approach"""
    
    def __init__(self, model_path=None, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = SlidingWindowCNN()
        self.model.to(self.device)
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
    
    def train(self, train_loader, val_loader, epochs=50, learning_rate=0.001):
        """Train the sliding window detection model"""
        print("Training sliding window detection model...")
        
        # Loss function
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # Optimizer
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=0.01)
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10)
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch_idx, (images, labels) in enumerate(train_loader):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                optimizer.zero_grad()
                
                # Forward pass
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                
                _, predicted = outputs.max(1)
                train_total += labels.size(0)
                train_correct += predicted.eq(labels).sum().item()
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(self.device)
                    labels = labels.to(self.device)
                    
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item()
                    
                    _, predicted = outputs.max(1)
                    val_total += labels.size(0)
                    val_correct += predicted.eq(labels).sum().item()
            
            # Update learning rate
            scheduler.step()
            
            print(f'Epoch {epoch+1}/{epochs}:')
            print(f'Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {100.*train_correct/train_total:.2f}%')
            print(f'Val Loss: {val_loss/len(val_loader):.4f}, Val Acc: {100.*val_correct/val_total:.2f}%')
    
    def detect_pedestrians(self, image, window_size=(224, 224), stride=32, confidence_threshold=0.5, iou_threshold=0.3):
        """Detect pedestrians using trained sliding window model"""
        self.model.eval()
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image_rgb.shape[:2]
        
        # Get window dimensions
        window_w, window_h = window_size
        
        detections = []
        
        # Transform for model input
        transform = A.Compose([
            A.Resize(height=224, width=224),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        # Sliding window approach
        for y in range(0, h - window_h + 1, stride):
            for x in range(0, w - window_w + 1, stride):
                try:
                    # Extract window
                    window = image_rgb[y:y + window_h, x:x + window_w]
                    
                    # Ensure window has correct size
                    if window.shape[:2] != (window_h, window_w):
                        continue
                    
                    # Preprocess window
                    transformed = transform(image=window)
                    window_tensor = transformed['image'].unsqueeze(0).to(self.device)
                    
                    # Make prediction
                    with torch.no_grad():
                        output = self.model(window_tensor)
                        probs = torch.softmax(output, dim=1)
                        confidence = probs[0][1].item()  # Probability of pedestrian class
                        
                        # If pedestrian detected with high confidence
                        if confidence > confidence_threshold:
                            detections.append({
                                'bbox': (x, y, x + window_w, y + window_h),
                                'confidence': confidence,
                                'class': 'pedestrian'
                            })
                            
                except Exception as e:
                    continue
        
        # Apply non-maximum suppression
        if len(detections) > 1:
            detections = self._apply_nms(detections, iou_threshold)
        
        return detections
    
    def _apply_nms(self, detections, iou_threshold=0.3):
        """Apply non-maximum suppression"""
        if len(detections) == 0:
            return detections
        
        # Sort by confidence (highest first)
        detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
        
        # Calculate IoU between all pairs
        def calculate_iou(box1, box2):
            x1_1, y1_1, x2_1, y2_1 = box1
            x1_2, y1_2, x2_2, y2_2 = box2
            
            # Calculate intersection
            x1_i = max(x1_1, x1_2)
            y1_i = max(y1_1, y1_2)
            x2_i = min(x2_1, x2_2)
            y2_i = min(y2_1, y2_2)
            
            if x2_i <= x1_i or y2_i <= y1_i:
                return 0.0
            
            intersection = (x2_i - x1_i) * (y2_i - y1_i)
            
            # Calculate union
            area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
            area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
            union = area1 + area2 - intersection
            
            return intersection / union if union > 0 else 0.0
        
        # Apply NMS
        kept_detections = []
        for detection in detections:
            keep = True
            for kept_detection in kept_detections:
                iou = calculate_iou(detection['bbox'], kept_detection['bbox'])
                if iou > iou_threshold:
                    keep = False
                    break
            
            if keep:
                kept_detections.append(detection)
        
        return kept_detections
    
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
    detector = SlidingWindowDetector()
    
    print("Sliding window detection model created!")
    print("To train this model, you need:")
    print("1. Images with pedestrians")
    print("2. Bounding box annotations")
    print("3. Training script with your dataset")
