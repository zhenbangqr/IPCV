"""
CNN Pedestrian Detection
Deep learning approach using Convolutional Neural Networks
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
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tqdm import tqdm
import time
import os
import json

class PedestrianDataset(Dataset):
    """Custom dataset for pedestrian detection"""
    
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

class PedestrianCNN(nn.Module):
    """Custom CNN architecture for pedestrian detection"""
    
    def __init__(self, num_classes=2, input_channels=3):
        super(PedestrianCNN, self).__init__()
        
        # Convolutional layers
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
        
        # Fully connected layers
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
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.dropout1(x)
        
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.dropout1(x)
        
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.dropout1(x)
        
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        x = self.dropout1(x)
        
        # Flatten the output
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        
        x = self.fc3(x)
        
        return x

class ResNetPedestrian(nn.Module):
    """ResNet-based model for pedestrian detection"""
    
    def __init__(self, num_classes=2, pretrained=True):
        super(ResNetPedestrian, self).__init__()
        
        # Load pretrained ResNet18
        self.resnet = models.resnet18(pretrained=pretrained)
        
        # Modify the final layer for binary classification
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        return self.resnet(x)

class CNNDetector:
    """CNN-based pedestrian detector"""
    
    def __init__(self, model_type='custom', device=None):
        """
        Initialize CNN detector
        
        Args:
            model_type (str): Type of model ('custom' or 'resnet')
            device (str): Device to use ('cuda' or 'cpu')
        """
        self.model_type = model_type
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"CNN: Using device: {self.device}")
        
        # Initialize model
        if model_type == 'custom':
            self.model = PedestrianCNN(num_classes=2)
        elif model_type == 'resnet':
            self.model = ResNetPedestrian(num_classes=2)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        self.model.to(self.device)
        
        # Training history
        self.training_history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'best_val_acc': 0.0
        }
        
        # Data transforms
        self.train_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.val_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def prepare_data(self, X_train, y_train, X_val, y_val, batch_size=32):
        """
        Prepare data loaders
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            batch_size (int): Batch size
            
        Returns:
            tuple: (train_loader, val_loader)
        """
        # Create datasets
        train_dataset = PedestrianDataset(X_train, y_train, self.train_transform)
        val_dataset = PedestrianDataset(X_val, y_val, self.val_transform)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
        
        return train_loader, val_loader
    
    def train(self, train_loader, val_loader, epochs=50, learning_rate=0.001, patience=10, callback=None):
        """
        Train the CNN model
        
        Args:
            train_loader, val_loader: Data loaders
            epochs (int): Number of training epochs
            learning_rate (float): Learning rate
            patience (int): Early stopping patience
            callback (function): Optional callback function for progress tracking
            
        Returns:
            dict: Training results
        """
        print(f"CNN: Training {self.model_type} CNN model...")
        
        # Loss function and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)
        
        # Early stopping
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
                output = self.model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                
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
                    output = self.model(data)
                    loss = criterion(output, target)
                    
                    val_loss += loss.item()
                    _, predicted = output.max(1)
                    val_total += target.size(0)
                    val_correct += predicted.eq(target).sum().item()
            
            # Calculate metrics
            train_acc = 100. * train_correct / train_total
            val_acc = 100. * val_correct / val_total
            
            # Update learning rate
            scheduler.step(val_acc)
            
            # Save training history
            self.training_history['train_loss'].append(train_loss / len(train_loader))
            self.training_history['train_acc'].append(train_acc)
            self.training_history['val_loss'].append(val_loss / len(val_loader))
            self.training_history['val_acc'].append(val_acc)
            
            print(f'CNN: Epoch {epoch+1}/{epochs}:')
            print(f'CNN: Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {train_acc:.2f}%')
            print(f'CNN: Val Loss: {val_loss/len(val_loader):.4f}, Val Acc: {val_acc:.2f}%')
            
            # Call callback function if provided
            if callback is not None:
                try:
                    callback(epoch + 1, epochs, train_loss/len(train_loader), 
                           val_loss/len(val_loader), train_acc/100.0, val_acc/100.0)
                except Exception as e:
                    print(f"CNN: Callback error: {e}")
            
            # Early stopping
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                # Save best model
                torch.save(self.model.state_dict(), f'data/models/best_cnn_{self.model_type}.pth')
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"CNN: Early stopping at epoch {epoch+1}")
                    break
        
        self.training_history['best_val_acc'] = best_val_acc
        print(f"CNN: Training completed. Best validation accuracy: {best_val_acc:.2f}%")
        
        return {
            'best_val_acc': best_val_acc,
            'training_history': self.training_history
        }
    
    def predict(self, X_test, batch_size=32):
        """
        Make predictions on test data
        
        Args:
            X_test (np.ndarray): Test images
            batch_size (int): Batch size
            
        Returns:
            tuple: (predictions, probabilities)
        """
        self.model.eval()
        
        # Create test dataset and loader
        test_dataset = PedestrianDataset(X_test, np.zeros(len(X_test)), self.val_transform)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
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
        """
        Evaluate model performance
        
        Args:
            X_test (np.ndarray): Test images
            y_test (np.ndarray): Test labels
            batch_size (int): Batch size
            
        Returns:
            dict: Evaluation metrics
        """
        print("CNN: Evaluating CNN model...")
        start_time = time.time()
        
        # Make predictions
        predictions, probabilities = self.predict(X_test, batch_size)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, predictions)
        
        # Classification report
        report = classification_report(y_test, predictions, output_dict=True)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, predictions)
        
        inference_time = time.time() - start_time
        
        results = {
            'accuracy': accuracy,
            'precision': report['weighted avg']['precision'],
            'recall': report['weighted avg']['recall'],
            'f1_score': report['weighted avg']['f1-score'],
            'confusion_matrix': cm,
            'classification_report': report,
            'inference_time': inference_time,
            'avg_inference_time_per_image': inference_time / len(X_test)
        }
        
        print(f"CNN: Accuracy: {accuracy:.4f}")
        print(f"CNN: Precision: {results['precision']:.4f}")
        print(f"CNN: Recall: {results['recall']:.4f}")
        print(f"CNN: F1-Score: {results['f1_score']:.4f}")
        print(f"CNN: Average inference time per image: {results['avg_inference_time_per_image']:.4f} seconds")
        
        return results
    
    def plot_training_history(self, save_path=None):
        """Plot training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot loss
        ax1.plot(self.training_history['train_loss'], label='Train Loss')
        ax1.plot(self.training_history['val_loss'], label='Validation Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Plot accuracy
        ax2.plot(self.training_history['train_acc'], label='Train Accuracy')
        ax2.plot(self.training_history['val_acc'], label='Validation Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_confusion_matrix(self, cm, save_path=None):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Non-Pedestrian', 'Pedestrian'],
                   yticklabels=['Non-Pedestrian', 'Pedestrian'])
        plt.title(f'Confusion Matrix - {self.model_type.upper()} CNN')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def save_model(self, model_path):
        """Save the trained model"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_type': self.model_type,
            'training_history': self.training_history
        }, model_path)
        print(f"CNN: Model saved to {model_path}")
    
    def load_model(self, model_path):
        """Load a trained model"""
        try:
            # Try with weights_only=False for PyTorch 2.6+ compatibility
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.training_history = checkpoint['training_history']
            print(f"CNN: Model loaded from {model_path}")
        except Exception as e:
            print(f"CNN: Error loading model: {str(e)}")
            # Fallback: try to load just the state dict
            try:
                checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                    print(f"CNN: Model state dict loaded from {model_path}")
                else:
                    # Assume it's just the state dict
                    self.model.load_state_dict(checkpoint)
                    print(f"CNN: Model state dict loaded from {model_path}")
            except Exception as e2:
                print(f"CNN: Failed to load model: {str(e2)}")
                raise

if __name__ == "__main__":
    # Example usage
    from data_preprocessing import PedestrianDataPreprocessor
    from sklearn.model_selection import train_test_split
    
    # Load and preprocess data
    preprocessor = PedestrianDataPreprocessor()
    df = preprocessor.load_inria_dataset()
    dataset = preprocessor.prepare_dataset(df, target_size=(64, 128), augment=True)
    
    # Split validation set
    X_train, X_val, y_train, y_val = train_test_split(
        dataset['X_train'], dataset['y_train'], 
        test_size=0.2, random_state=42, stratify=dataset['y_train']
    )
    
    # Initialize and train CNN
    cnn_detector = CNNDetector(model_type='custom')
    train_loader, val_loader = cnn_detector.prepare_data(X_train, y_train, X_val, y_val)
    
    training_results = cnn_detector.train(train_loader, val_loader, epochs=30)
    
    # Evaluate model
    evaluation_results = cnn_detector.evaluate(dataset['X_test'], dataset['y_test'])
    
    # Plot results
    cnn_detector.plot_training_history()
    cnn_detector.plot_confusion_matrix(evaluation_results['confusion_matrix'])
    
    # Save model
    cnn_detector.save_model("data/models/cnn_model.pth")
    
    print("CNN: CNN training and evaluation completed!")
