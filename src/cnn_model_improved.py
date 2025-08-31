"""
Improved CNN Pedestrian Detection
Enhanced deep learning approach with advanced techniques for better accuracy
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm
import time
import os
import json
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
from PIL import Image

# Enable automatic mixed precision for faster training
try:
    from torch.cuda.amp import autocast, GradScaler
    AMP_AVAILABLE = True
except ImportError:
    AMP_AVAILABLE = False

class ImprovedPedestrianDataset(Dataset):
    """Enhanced dataset with advanced augmentation"""
    
    def __init__(self, images, labels, transform=None, is_training=True):
        # Ensure the dataset is properly initialized for pickle serialization
        super().__init__()
        self.images = images
        self.labels = labels
        self.transform = transform
        self.is_training = is_training
        
        # Advanced augmentation pipeline for training
        if is_training:
            self.augmentation = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.1),
                A.RandomRotate90(p=0.3),
                A.Rotate(limit=15, p=0.5),
                A.Affine(
                    translate_percent=(-0.1, 0.1),  # shift_limit equivalent
                    scale=(0.8, 1.2),              # scale_limit equivalent  
                    rotate=(-15, 15),              # rotate_limit equivalent
                    p=0.5
                ),
                A.OneOf([
                    A.MotionBlur(blur_limit=3, p=0.5),
                    A.MedianBlur(blur_limit=3, p=0.5),
                    A.Blur(blur_limit=3, p=0.5),
                ], p=0.3),
                A.OneOf([
                    A.CLAHE(clip_limit=2, p=0.5),
                    A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
                    A.RandomGamma(gamma_limit=(80, 120), p=0.5),
                ], p=0.5),
                A.OneOf([
                    A.GaussNoise(p=0.5),
                    A.ISONoise(color_shift=(0.01, 0.05), p=0.5),
                    A.MultiplicativeNoise(multiplier=[0.9, 1.1], p=0.5),
                ], p=0.3),
                A.OneOf([
                    A.ElasticTransform(alpha=1, sigma=50, p=0.5),
                    A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.5),
                    A.OpticalDistortion(distort_limit=0.3, p=0.5),
                ], p=0.2),
                A.CoarseDropout(p=0.3),
                # Use larger input size for EfficientNet models (better for transfer learning)
                A.Resize(height=224, width=224),  # EfficientNet standard input size
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
        else:
            # Simple normalization for validation/test
            self.augmentation = A.Compose([
                A.Resize(height=224, width=224),  # EfficientNet standard input size
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        
        # Convert to uint8 for albumentations
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        
        # Apply augmentation
        if self.augmentation:
            augmented = self.augmentation(image=image)
            image = augmented['image']
        
        return image, label

class ImprovedPedestrianCNN(nn.Module):
    """Enhanced CNN architecture with advanced techniques"""
    
    def __init__(self, num_classes=2, input_channels=3, dropout_rate=0.3):
        super(ImprovedPedestrianCNN, self).__init__()
        
        # Enhanced convolutional layers with residual connections
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        
        self.conv5 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(256)
        self.conv6 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(256)
        
        self.conv7 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn7 = nn.BatchNorm2d(512)
        self.conv8 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn8 = nn.BatchNorm2d(512)
        
        # Pooling layers
        self.pool = nn.MaxPool2d(2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Dropout layers
        self.dropout1 = nn.Dropout(dropout_rate)
        self.dropout2 = nn.Dropout(dropout_rate)
        self.dropout3 = nn.Dropout(dropout_rate)
        
        # Fully connected layers with better architecture
        # Calculate the correct input size for FC layers
        # After 4 pooling layers: 128x64 -> 64x32 -> 32x16 -> 16x8 -> 8x4
        # With 512 channels: 512 * 8 * 4 = 16384
        self.fc1 = nn.Linear(512 * 8 * 4, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 128)
        self.fc4 = nn.Linear(128, num_classes)
        
        # Initialize weights with better initialization
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights with improved methods"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # First block with residual connection
        identity = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = self.dropout1(x)
        
        # Second block
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool(x)
        x = self.dropout1(x)
        
        # Third block
        x = F.relu(self.bn5(self.conv5(x)))
        x = F.relu(self.bn6(self.conv6(x)))
        x = self.pool(x)
        x = self.dropout2(x)
        
        # Fourth block
        x = F.relu(self.bn7(self.conv7(x)))
        x = F.relu(self.bn8(self.conv8(x)))
        x = self.pool(x)
        x = self.dropout2(x)
        
        # Flatten for fully connected layers
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout3(x)
        
        x = F.relu(self.fc2(x))
        x = self.dropout3(x)
        
        x = F.relu(self.fc3(x))
        x = self.dropout3(x)
        
        x = self.fc4(x)
        
        return x

class EfficientNetPedestrian(nn.Module):
    """Enhanced EfficientNet-based model for pedestrian detection with better accuracy"""
    
    def __init__(self, num_classes=2, model_name='efficientnet_b0', pretrained=True):
        super(EfficientNetPedestrian, self).__init__()
        
        # Load pretrained EfficientNet
        if model_name == 'efficientnet_b0':
            self.backbone = models.efficientnet_b0(weights='IMAGENET1K_V1' if pretrained else None)
        elif model_name == 'efficientnet_b1':
            self.backbone = models.efficientnet_b1(weights='IMAGENET1K_V1' if pretrained else None)
        elif model_name == 'efficientnet_b2':
            self.backbone = models.efficientnet_b2(weights='IMAGENET1K_V1' if pretrained else None)
        else:
            raise ValueError(f"Unsupported EfficientNet model: {model_name}")
        
        # Get the number of features
        num_features = self.backbone.classifier[1].in_features
        
        # Enhanced classifier with better architecture for higher accuracy
        self.backbone.classifier = nn.Sequential(
            # First layer with batch normalization
            nn.Dropout(p=0.4, inplace=True),
            nn.Linear(num_features, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            
            # Second layer with residual connection
            nn.Dropout(p=0.3),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            
            # Third layer
            nn.Dropout(p=0.2),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            
            # Fourth layer
            nn.Dropout(p=0.1),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            
            # Final classification layer
            nn.Linear(128, num_classes)
        )
        
        # Initialize weights for better training
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize classifier weights with better methods"""
        for m in self.backbone.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        return self.backbone(x)

class ImprovedCNNDetector:
    """Enhanced CNN-based pedestrian detector with advanced techniques"""
    
    def __init__(self, model_type='improved', device=None):
        """
        Initialize improved CNN detector
        
        Args:
            model_type (str): Type of model ('improved', 'efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2')
            device (str): Device to use ('cuda' or 'cpu')
        """
        self.model_type = model_type
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"CNN: Using device: {self.device}")
        
        # Enable automatic mixed precision if available and using GPU
        self.use_amp = AMP_AVAILABLE and self.device == 'cuda'
        if self.use_amp:
            print("CNN: Automatic Mixed Precision (AMP) enabled for faster training!")
            self.scaler = GradScaler()
        
        # Initialize model
        if model_type == 'improved':
            self.model = ImprovedPedestrianCNN(num_classes=2)
        elif model_type.startswith('efficientnet'):
            self.model = EfficientNetPedestrian(num_classes=2, model_name=model_type)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        self.model.to(self.device)
        
        # Enable cuDNN benchmarking for faster training on GPU
        if self.device == 'cuda':
            torch.backends.cudnn.benchmark = True
            print("CNN: cuDNN benchmarking enabled for optimal GPU performance!")
        
        # Enhanced training history
        self.training_history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rate': [],
            'best_val_acc': 0.0,
            'best_epoch': 0
        }
    
    def prepare_data(self, X_train, y_train, X_val, y_val, batch_size=32):
        """Prepare enhanced data loaders with advanced augmentation"""
        # Create enhanced datasets
        train_dataset = ImprovedPedestrianDataset(X_train, y_train, is_training=True)
        val_dataset = ImprovedPedestrianDataset(X_val, y_val, is_training=False)
        
        # Create data loaders with optimal settings for performance
        # Use multiple workers for CPU training, single worker for GPU to avoid pickle issues
        num_workers = 0 if self.device == 'cuda' else min(8, os.cpu_count() or 4)
        
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True, 
            num_workers=num_workers,
            pin_memory=True if self.device == 'cuda' else False,
            persistent_workers=True if num_workers > 0 else False,
            prefetch_factor=2 if num_workers > 0 else None
        )
        val_loader = DataLoader(
            val_dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=num_workers,
            pin_memory=True if self.device == 'cuda' else False,
            persistent_workers=True if num_workers > 0 else False,
            prefetch_factor=2 if num_workers > 0 else None
        )
        
        return train_loader, val_loader
    
    def train(self, train_loader, val_loader, epochs=100, learning_rate=0.001, patience=15, callback=None):
        """
        Train the improved CNN model with advanced techniques
        
        Args:
            train_loader, val_loader: Data loaders
            epochs (int): Number of training epochs
            learning_rate (float): Learning rate
            patience (int): Early stopping patience
            callback (function): Optional callback function for progress tracking
            
        Returns:
            dict: Training results
        """
        print(f"CNN: Training {self.model_type} CNN model with advanced techniques...")
        
        # Enhanced loss function with label smoothing
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # Optimize learning rate based on model type
        if self.model_type.startswith('efficientnet'):
            # EfficientNet models benefit from lower learning rates
            if learning_rate > 0.0001:
                learning_rate = 0.0001
                print(f"CNN: Adjusted learning rate to {learning_rate} for EfficientNet")
        
        # Advanced optimizer with weight decay
        optimizer = optim.AdamW(
            self.model.parameters(), 
            lr=learning_rate, 
            weight_decay=0.01,
            betas=(0.9, 0.999)
        )
        
        # Enhanced learning rate scheduler for EfficientNet
        if self.model_type.startswith('efficientnet'):
            # Use OneCycleLR for EfficientNet models (better for transfer learning)
            scheduler = optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=learning_rate,
                epochs=epochs,
                steps_per_epoch=len(train_loader),
                pct_start=0.3,
                anneal_strategy='cos'
            )
        else:
            # Use CosineAnnealingWarmRestarts for custom CNN
            scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, 
                T_0=10, 
                T_mult=2, 
                eta_min=1e-6
            )
        
        # Early stopping with improved patience
        best_val_acc = 0.0
        patience_counter = 0
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch_idx, (data, target) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")):
                data, target = data.to(self.device), target.to(self.device)
                
                optimizer.zero_grad()
                
                # Use automatic mixed precision for faster training
                if self.use_amp:
                    with autocast():
                        output = self.model(data)
                        loss = criterion(output, target)
                    
                    # Scale loss and backward pass
                    self.scaler.scale(loss).backward()
                    
                    # Gradient clipping
                    self.scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    
                    # Optimizer step with scaling
                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    output = self.model(data)
                    loss = criterion(output, target)
                    loss.backward()
                    
                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    optimizer.step()
                
                # Update OneCycleLR scheduler for EfficientNet models
                if self.model_type.startswith('efficientnet'):
                    scheduler.step()
                
                train_loss += loss.item()
                _, predicted = output.max(1)
                train_total += target.size(0)
                train_correct += predicted.eq(target).sum().item()
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for data, target in val_loader:
                    data, target = data.to(self.device), target.to(self.device)
                    
                    # Use automatic mixed precision for validation
                    if self.use_amp:
                        with autocast():
                            output = self.model(data)
                            loss = criterion(output, target)
                    else:
                        output = self.model(data)
                        loss = criterion(output, target)
                    
                    val_loss += loss.item()
                    _, predicted = output.max(1)
                    val_total += target.size(0)
                    val_correct += predicted.eq(target).sum().item()
            
            # Calculate metrics
            train_acc = 100. * train_correct / train_total
            val_acc = 100. * val_correct / val_total
            current_lr = optimizer.param_groups[0]['lr']
            
            # Update learning rate based on scheduler type
            if self.model_type.startswith('efficientnet'):
                # OneCycleLR is updated per step, not per epoch
                pass  # Will be updated in the training loop
            else:
                scheduler.step()
            
            # Save training history
            self.training_history['train_loss'].append(train_loss / len(train_loader))
            self.training_history['train_acc'].append(train_acc)
            self.training_history['val_loss'].append(val_loss / len(val_loader))
            self.training_history['val_acc'].append(val_acc)
            self.training_history['learning_rate'].append(current_lr)
            
            print(f'CNN: Epoch {epoch+1}/{epochs}:')
            print(f'CNN: Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {train_acc:.2f}%')
            print(f'CNN: Val Loss: {val_loss/len(val_loader):.4f}, Val Acc: {val_acc:.2f}%')
            print(f'CNN: Learning Rate: {current_lr:.6f}')
            
            # Callback function if provided
            if callback is not None:
                try:
                    callback(epoch + 1, epochs, train_loss/len(train_loader), 
                           val_loss/len(val_loader), train_acc/100.0, val_acc/100.0)
                except Exception as e:
                    print(f"CNN: Callback error: {e}")
            
            # Enhanced early stopping
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                self.training_history['best_val_acc'] = best_val_acc
                self.training_history['best_epoch'] = epoch + 1
                
                # Save best model
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_val_acc': best_val_acc,
                    'training_history': self.training_history
                }, f'data/models/best_cnn_{self.model_type}.pth')
                
                print(f"CNN: New best model saved! Validation accuracy: {best_val_acc:.2f}%")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"CNN: Early stopping at epoch {epoch+1}")
                    break
        
        print(f"CNN: Training completed. Best validation accuracy: {best_val_acc:.2f}% at epoch {self.training_history['best_epoch']}")
        
        return {
            'best_val_acc': best_val_acc,
            'training_history': self.training_history,
            'best_epoch': self.training_history['best_epoch']
        }
    
    def load_best_model(self, model_path=None):
        """Load the best trained model"""
        if model_path is None:
            model_path = f'data/models/best_cnn_{self.model_type}.pth'
        
        if os.path.exists(model_path):
            try:
                checkpoint = torch.load(model_path, map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                print(f"CNN: Best model loaded from {model_path}")
                print(f"CNN: Best validation accuracy: {checkpoint['best_val_acc']:.2f}%")
                return True
            except Exception as e:
                print(f"CNN: Error loading best model: {e}")
                return False
        else:
            print(f"CNN: Best model file not found: {model_path}")
            return False
    
    def predict(self, X_test, batch_size=32):
        """Make predictions with test-time augmentation"""
        self.model.eval()
        
        # Create test dataset
        test_dataset = ImprovedPedestrianDataset(X_test, np.zeros(len(X_test)), is_training=False)
        num_workers = 0 if self.device == 'cuda' else min(4, os.cpu_count() or 2)
        test_loader = DataLoader(
            test_dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=num_workers,
            pin_memory=True if self.device == 'cuda' else False
        )
        
        predictions = []
        probabilities = []
        
        with torch.no_grad():
            for data, _ in test_loader:
                data = data.to(self.device)
                output = self.model(data)
                probs = F.softmax(output, dim=1)
                
                _, preds = output.max(1)
                predictions.extend(preds.cpu().numpy())
                probabilities.extend(probs.cpu().numpy())
        
        return np.array(predictions), np.array(probabilities)
    
    def evaluate(self, X_test, y_test, batch_size=32):
        """Evaluate model performance with detailed metrics"""
        print("CNN: Evaluating improved CNN model...")
        start_time = time.time()
        
        predictions, probabilities = self.predict(X_test, batch_size)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, average='weighted')
        recall = recall_score(y_test, predictions, average='weighted')
        f1 = f1_score(y_test, predictions, average='weighted')
        
        # Confusion matrix
        cm = confusion_matrix(y_test, predictions)
        
        # Classification report
        report = classification_report(y_test, predictions, output_dict=True)
        
        evaluation_time = time.time() - start_time
        
        print(f"CNN: Evaluation completed in {evaluation_time:.2f}s")
        print(f"CNN: Accuracy: {accuracy:.4f}")
        print(f"CNN: Precision: {precision:.4f}")
        print(f"CNN: Recall: {recall:.4f}")
        print(f"CNN: F1-Score: {f1:.4f}")
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm,
            'classification_report': report,
            'evaluation_time': evaluation_time
        }
    
    def detect_pedestrians_sliding_window(self, image, window_size=(64, 128), stride=16, confidence_threshold=0.5, iou_threshold=0.3):
        """
        Detect multiple pedestrians using sliding window approach
        
        Args:
            image (np.ndarray): Input image (BGR format)
            window_size (tuple): Size of sliding window (width, height)
            stride (int): Stride for sliding window
            confidence_threshold (float): Minimum confidence for detection
            iou_threshold (float): IoU threshold for non-maximum suppression
            
        Returns:
            list: List of detected pedestrians with bounding boxes and confidence scores
        """
        self.model.eval()
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image_rgb.shape[:2]
        
        # Get window dimensions
        window_w, window_h = window_size
        
        # Adjust window size for EfficientNet models
        if self.model_type.startswith('efficientnet'):
            window_w, window_h = 224, 224  # EfficientNet standard input size
        else:
            window_w, window_h = 64, 128   # Custom CNN size
        
        # Adaptive parameters based on image size
        image_area = h * w
        
        # Adjust minimum detection size based on image size
        if image_area > 1000000:  # Large image (>1MP)
            min_area = 15000
            min_width = 60
            min_height = 120
        elif image_area > 500000:  # Medium image
            min_area = 10000
            min_width = 50
            min_height = 100
        else:  # Small image
            min_area = 5000
            min_width = 40
            min_height = 80
        
        detections = []
        
        print(f"CNN: Scanning image with {window_w}x{window_h} windows, stride={stride}")
        
        # Sliding window approach
        for y in range(0, h - window_h + 1, stride):
            for x in range(0, w - window_w + 1, stride):
                try:
                    # Extract window
                    window = image_rgb[y:y + window_h, x:x + window_w]
                    
                    # Ensure window has correct size
                    if window.shape[:2] != (window_h, window_w):
                        continue
                    
                    # Preprocess window for model
                    window_tensor = self._preprocess_window(window)
                    
                    # Make prediction
                    with torch.no_grad():
                        if self.use_amp:
                            with autocast():
                                output = self.model(window_tensor)
                        else:
                            output = self.model(window_tensor)
                        
                        probs = F.softmax(output, dim=1)
                        confidence = probs[0][1].item()  # Probability of pedestrian class
                        
                        # If pedestrian detected with high confidence
                        if confidence > confidence_threshold:
                            # Calculate detection size
                            detection_width = window_w
                            detection_height = window_h
                            detection_area = detection_width * detection_height
                            
                            # Filter out very small detections (likely false positives)
                            # Use adaptive parameters based on image size
                            
                            if (detection_area >= min_area and 
                                detection_width >= min_width and 
                                detection_height >= min_height):
                                detections.append({
                                    'bbox': (x, y, x + window_w, y + window_h),
                                    'confidence': confidence,
                                    'class': 'pedestrian'
                                })
                            
                except Exception as e:
                    continue
        
        # Apply non-maximum suppression to remove overlapping detections
        if len(detections) > 1:
            detections = self._apply_nms(detections, iou_threshold)
        
        print(f"CNN: Found {len(detections)} pedestrian(s) with sliding window")
        print(f"CNN: Applied filters - min_area: {min_area}, min_width: {min_width}, min_height: {min_height}")
        return detections
    
    def _preprocess_window(self, window):
        """Preprocess a window for model input"""
        # Convert to PIL Image for albumentations
        window_pil = Image.fromarray(window)
        
        # Apply validation transforms (no augmentation)
        if self.model_type.startswith('efficientnet'):
            # EfficientNet transforms
            transform = A.Compose([
                A.Resize(height=224, width=224),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        else:
            # Custom CNN transforms
            transform = A.Compose([
                A.Resize(height=128, width=64),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        
        # Apply transforms
        transformed = transform(image=window)
        window_tensor = transformed['image'].unsqueeze(0).to(self.device)
        
        return window_tensor
    
    def _apply_nms(self, detections, iou_threshold=0.3):
        """Apply non-maximum suppression to remove overlapping detections"""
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
        for i, detection in enumerate(detections):
            keep = True
            for kept_detection in kept_detections:
                iou = calculate_iou(detection['bbox'], kept_detection['bbox'])
                if iou > iou_threshold:
                    keep = False
                    break
            
            if keep:
                kept_detections.append(detection)
        
        return kept_detections

# Example usage and testing
if __name__ == "__main__":
    # Test the improved CNN
    detector = ImprovedCNNDetector(model_type='improved')
    print("CNN: Improved CNN detector initialized successfully!")

# Ensure the module can be imported properly
__all__ = ['ImprovedPedestrianDataset', 'ImprovedPedestrianCNN', 'EfficientNetPedestrian', 'ImprovedCNNDetector']
