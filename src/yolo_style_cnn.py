"""
YOLO-Style CNN for Multiple Pedestrian Detection
Implement YOLO-style detection using CNN backbone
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
import xml.etree.ElementTree as ET

class YOLOStyleCNN(nn.Module):
    """YOLO-style CNN for multiple pedestrian detection"""
    
    def __init__(self, num_classes=1, grid_size=7):
        super(YOLOStyleCNN, self).__init__()
        
        self.grid_size = grid_size
        self.num_classes = num_classes
        
        # Simple CNN backbone for feature extraction
        self.backbone = nn.Sequential(
            # Initial conv layers
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            # Feature extraction layers
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        # YOLO-style detection head
        self.detection_head = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # Final detection layer: (x, y, w, h, confidence, class)
            nn.Conv2d(128, 5 + num_classes, kernel_size=1)
        )
        
        # Global average pooling to get grid features
        self.global_pool = nn.AdaptiveAvgPool2d((grid_size, grid_size))
    
    def forward(self, x):
        # Extract features from backbone
        features = self.backbone(x)
        
        # Apply global average pooling to get grid features
        grid_features = self.global_pool(features)
        
        # Apply detection head
        detections = self.detection_head(grid_features)
        
        # Reshape to grid format: (batch_size, grid_size, grid_size, 5 + num_classes)
        batch_size = detections.shape[0]
        detections = detections.view(batch_size, self.grid_size, self.grid_size, 5 + self.num_classes)
        
        return detections

class YOLOStyleDataset(Dataset):
    """Dataset for YOLO-style training"""
    
    def __init__(self, images_dir, annotations_file, grid_size=7, transform=None):
        self.images_dir = images_dir
        self.grid_size = grid_size
        self.transform = transform
        
        # Load annotations
        self.annotations = self._load_annotations(annotations_file)
        
    def _load_annotations(self, annotations_file):
        """Load bounding box annotations"""
        annotations = []
        
        if os.path.exists(annotations_file):
            with open(annotations_file, 'r') as f:
                data = json.load(f)
                
            for image_name, bboxes in data.items():
                image_path = os.path.join(self.images_dir, image_name)
                if os.path.exists(image_path):
                    annotations.append({
                        'image_path': image_path,
                        'bboxes': bboxes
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
        
        # Create target grid
        target_grid = self._create_target_grid(bboxes, image.shape[:2])
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        
        return image, target_grid
    
    def _create_target_grid(self, bboxes, image_shape):
        """Create target grid for YOLO-style training"""
        h, w = image_shape
        grid_h, grid_w = self.grid_size, self.grid_size
        
        # Initialize target grid: (grid_h, grid_w, 5 + num_classes)
        target_grid = np.zeros((grid_h, grid_w, 6))  # x, y, w, h, confidence, class
        
        for bbox in bboxes:
            # bbox format: [x1, y1, x2, y2, class_id]
            x1, y1, x2, y2, class_id = bbox
            
            # Convert to center coordinates and size
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            bbox_w = x2 - x1
            bbox_h = y2 - y1
            
            # Convert to grid coordinates
            grid_x = int(center_x * grid_w / w)
            grid_y = int(center_y * grid_h / h)
            
            # Ensure grid coordinates are within bounds
            grid_x = max(0, min(grid_w - 1, grid_x))
            grid_y = max(0, min(grid_h - 1, grid_y))
            
            # Convert to relative coordinates within grid cell
            cell_x = (center_x * grid_w / w) - grid_x
            cell_y = (center_y * grid_h / h) - grid_y
            
            # Convert to relative width and height
            cell_w = bbox_w / w
            cell_h = bbox_h / h
            
            # Set target values
            target_grid[grid_y, grid_x, 0] = cell_x  # x
            target_grid[grid_y, grid_x, 1] = cell_y  # y
            target_grid[grid_y, grid_x, 2] = cell_w  # width
            target_grid[grid_y, grid_x, 3] = cell_h  # height
            target_grid[grid_y, grid_x, 4] = 1.0     # confidence
            target_grid[grid_y, grid_x, 5] = class_id  # class
        
        return torch.FloatTensor(target_grid)

class YOLOStylePascalVOCDataset(Dataset):
    """Pascal VOC dataset for YOLO-style training"""
    
    def __init__(self, dataset_dict, grid_size=7, transform=None, target_size=(224, 224)):
        self.dataset_dict = dataset_dict
        self.grid_size = grid_size
        self.transform = transform
        self.target_size = target_size
        
        # Extract data from dataset dict
        self.images = dataset_dict['X_train'] if 'X_train' in dataset_dict else dataset_dict['X_test']
        self.labels = dataset_dict['y_train'] if 'y_train' in dataset_dict else dataset_dict['y_test']
        
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        # Get image and label
        image = self.images[idx]
        label = self.labels[idx]
        
        # Convert to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = image
        else:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize image to target size
        image_resized = cv2.resize(image_rgb, self.target_size)
        
        # Create dummy bounding boxes based on label
        # For binary classification, we'll create a simple bounding box
        bboxes = []
        if label == 1:  # Pedestrian
            # Create a simple bounding box in the center
            h, w = self.target_size
            center_x, center_y = w // 2, h // 2
            bbox_w, bbox_h = w // 4, h // 2
            x1 = center_x - bbox_w // 2
            y1 = center_y - bbox_h // 2
            x2 = center_x + bbox_w // 2
            y2 = center_y + bbox_h // 2
            bboxes = [[x1, y1, x2, y2, 1]]  # class_id = 1 for pedestrian
        
        # Create target grid
        target_grid = self._create_target_grid(bboxes, self.target_size)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image_resized)
            image_tensor = transformed['image']
        else:
            # Basic normalization
            image_tensor = torch.from_numpy(image_resized).float() / 255.0
            image_tensor = image_tensor.permute(2, 0, 1)  # HWC to CHW
        
        return image_tensor, target_grid
    
    def _create_target_grid(self, bboxes, image_shape):
        """Create target grid for YOLO-style training"""
        h, w = image_shape
        grid_h, grid_w = self.grid_size, self.grid_size
        
        # Initialize target grid: (grid_h, grid_w, 5 + num_classes)
        target_grid = np.zeros((grid_h, grid_w, 6))  # x, y, w, h, confidence, class
        
        for bbox in bboxes:
            # bbox format: [x1, y1, x2, y2, class_id]
            x1, y1, x2, y2, class_id = bbox
            
            # Convert to center coordinates and size
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            bbox_w = x2 - x1
            bbox_h = y2 - y1
            
            # Convert to grid coordinates
            grid_x = int(center_x * grid_w / w)
            grid_y = int(center_y * grid_h / h)
            
            # Ensure grid coordinates are within bounds
            grid_x = max(0, min(grid_w - 1, grid_x))
            grid_y = max(0, min(grid_h - 1, grid_y))
            
            # Convert to relative coordinates within grid cell
            cell_x = (center_x * grid_w / w) - grid_x
            cell_y = (center_y * grid_h / h) - grid_y
            
            # Convert to relative width and height
            cell_w = bbox_w / w
            cell_h = bbox_h / h
            
            # Set target values
            target_grid[grid_y, grid_x, 0] = cell_x  # x
            target_grid[grid_y, grid_x, 1] = cell_y  # y
            target_grid[grid_y, grid_x, 2] = cell_w  # width
            target_grid[grid_y, grid_x, 3] = cell_h  # height
            target_grid[grid_y, grid_x, 4] = 1.0     # confidence
            target_grid[grid_y, grid_x, 5] = class_id  # class
        
        return torch.FloatTensor(target_grid)

class YOLOStyleLoss(nn.Module):
    """Custom loss function for YOLO-style detection"""
    
    def __init__(self, lambda_coord=5.0, lambda_noobj=0.5):
        super(YOLOStyleLoss, self).__init__()
        self.lambda_coord = lambda_coord
        self.lambda_noobj = lambda_noobj
        self.mse_loss = nn.MSELoss(reduction='sum')
        
    def forward(self, predictions, targets):
        """
        Compute YOLO-style loss
        
        Args:
            predictions: (batch_size, grid_size, grid_size, 5 + num_classes)
            targets: (batch_size, grid_size, grid_size, 5 + num_classes)
        """
        batch_size = predictions.shape[0]
        
        # Extract components
        pred_xy = predictions[..., :2]  # x, y
        pred_wh = predictions[..., 2:4]  # width, height
        pred_conf = predictions[..., 4]  # confidence
        pred_cls = predictions[..., 5:]  # class probabilities
        
        target_xy = targets[..., :2]
        target_wh = targets[..., 2:4]
        target_conf = targets[..., 4]
        target_cls = targets[..., 5:]
        
        # Create object mask (where there are objects)
        obj_mask = target_conf > 0.5
        noobj_mask = ~obj_mask
        
        # Coordinate loss (only for cells with objects)
        coord_loss = self.mse_loss(pred_xy[obj_mask], target_xy[obj_mask]) + \
                    self.mse_loss(pred_wh[obj_mask], target_wh[obj_mask])
        
        # Confidence loss
        conf_loss_obj = self.mse_loss(pred_conf[obj_mask], target_conf[obj_mask])
        conf_loss_noobj = self.mse_loss(pred_conf[noobj_mask], target_conf[noobj_mask])
        conf_loss = conf_loss_obj + self.lambda_noobj * conf_loss_noobj
        
        # Class loss (only for cells with objects)
        class_loss = self.mse_loss(pred_cls[obj_mask], target_cls[obj_mask])
        
        # Total loss
        total_loss = self.lambda_coord * coord_loss + conf_loss + class_loss
        
        return total_loss

class YOLOStyleDetector:
    """YOLO-style detector for multiple pedestrians"""
    
    def __init__(self, model_path=None, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = YOLOStyleCNN()
        self.model.to(self.device)
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
    
    def train(self, train_loader, val_loader, epochs=50, learning_rate=0.001):
        """Train the YOLO-style detection model"""
        print("Training YOLO-style detection model...")
        
        # Custom loss function for YOLO-style detection
        criterion = YOLOStyleLoss()
        
        # Optimizer
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=0.01)
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10)
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            for batch_idx, (images, targets) in enumerate(train_loader):
                images = images.to(self.device)
                targets = targets.to(self.device)
                
                optimizer.zero_grad()
                
                # Forward pass
                predictions = self.model(images)
                
                # Calculate loss
                loss = criterion(predictions, targets)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for images, targets in val_loader:
                    images = images.to(self.device)
                    targets = targets.to(self.device)
                    
                    predictions = self.model(images)
                    loss = criterion(predictions, targets)
                    
                    val_loss += loss.item()
            
            # Update learning rate
            scheduler.step()
            
            print(f'Epoch {epoch+1}/{epochs}:')
            print(f'Train Loss: {train_loss/len(train_loader):.4f}')
            print(f'Val Loss: {val_loss/len(val_loader):.4f}')
    
    def detect_pedestrians(self, image, confidence_threshold=0.5, iou_threshold=0.3):
        """Detect pedestrians using YOLO-style model"""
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
            # Get predictions
            predictions = self.model(image_tensor)
            
            # Convert predictions to bounding boxes
            detections = self._predictions_to_bboxes(predictions[0], image.shape[:2], confidence_threshold)
            
            # Apply non-maximum suppression
            detections = self._non_max_suppression(detections, iou_threshold)
            
            return detections
    
    def _predictions_to_bboxes(self, predictions, image_shape, confidence_threshold):
        """Convert model predictions to bounding boxes"""
        detections = []
        grid_size = predictions.shape[0]
        
        for grid_y in range(grid_size):
            for grid_x in range(grid_size):
                pred = predictions[grid_y, grid_x]
                
                # Extract prediction components
                x, y, w, h, conf, cls = pred[:6]
                
                # Check confidence threshold
                if conf < confidence_threshold:
                    continue
                
                # Convert grid coordinates to image coordinates
                img_h, img_w = image_shape
                cell_w = img_w / grid_size
                cell_h = img_h / grid_size
                
                # Calculate bounding box coordinates
                center_x = (grid_x + x) * cell_w
                center_y = (grid_y + y) * cell_h
                bbox_w = w * img_w
                bbox_h = h * img_h
                
                x1 = max(0, center_x - bbox_w / 2)
                y1 = max(0, center_y - bbox_h / 2)
                x2 = min(img_w, center_x + bbox_w / 2)
                y2 = min(img_h, center_y + bbox_h / 2)
                
                detections.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': float(conf),
                    'class': int(cls)
                })
        
        return detections
    
    def _non_max_suppression(self, detections, iou_threshold):
        """Apply non-maximum suppression to remove overlapping detections"""
        if not detections:
            return detections
        
        # Sort by confidence
        detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
        
        filtered_detections = []
        while detections:
            # Take the detection with highest confidence
            best = detections.pop(0)
            filtered_detections.append(best)
            
            # Remove overlapping detections
            remaining = []
            for detection in detections:
                iou = self._calculate_iou(best['bbox'], detection['bbox'])
                if iou < iou_threshold:
                    remaining.append(detection)
            
            detections = remaining
        
        return filtered_detections
    
    def _calculate_iou(self, bbox1, bbox2):
        """Calculate Intersection over Union between two bounding boxes"""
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
    
    def save_model(self, model_path):
        """Save the trained model"""
        # Save in new format (direct state dict)
        torch.save(self.model.state_dict(), model_path)
        print(f"Model saved to {model_path}")
    
    def load_model(self, model_path):
        """Load a trained model"""
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Handle both old and new model formats
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            # Old format with model_state_dict and model_config
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Model loaded from {model_path} (old format)")
        else:
            # New format with direct state dict
            self.model.load_state_dict(checkpoint)
            print(f"Model loaded from {model_path}")

# Example usage
if __name__ == "__main__":
    # Create detector
    detector = YOLOStyleDetector()
    
    print("YOLO-style detection model created!")
    print("This is the most effective approach for multiple pedestrian detection.")
    print("To train this model, you need:")
    print("1. Images with pedestrians")
    print("2. Bounding box annotations")
    print("3. Training script with your dataset")
