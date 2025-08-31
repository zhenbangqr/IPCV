"""
YOLO Pedestrian Detection
Real-time object detection using YOLOv5
"""

import cv2
import numpy as np
import torch
from ultralytics import YOLO
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tqdm import tqdm
import time
import os
import json
import yaml

class YOLOPedestrianDetector:
    """YOLO-based pedestrian detector"""
    
    def __init__(self, model_size='n', device=None):
        """
        Initialize YOLO detector
        
        Args:
            model_size (str): YOLO model size ('n', 's', 'm', 'l', 'x')
            device (str): Device to use ('cuda' or 'cpu')
        """
        self.model_size = model_size
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"YOLO: Using device: {self.device}")
        
        # Load YOLO model
        self.model = YOLO(f'yolov5{model_size}.pt')
        self.model.to(self.device)
        
        # Training history
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'mAP': [],
            'best_mAP': 0.0
        }
        
        # Class names for pedestrian detection
        self.class_names = ['person']  # YOLO's default class for person detection
    
    def prepare_yolo_dataset(self, data_dir, output_dir):
        """
        Prepare dataset in YOLO format
        
        Args:
            data_dir (str): Directory containing images and labels
            output_dir (str): Output directory for YOLO dataset
        """
        print("YOLO: Preparing YOLO dataset...")
        
        # Create YOLO dataset structure
        yolo_dir = os.path.join(output_dir, "yolo_dataset")
        os.makedirs(yolo_dir, exist_ok=True)
        os.makedirs(os.path.join(yolo_dir, "images", "train"), exist_ok=True)
        os.makedirs(os.path.join(yolo_dir, "images", "val"), exist_ok=True)
        os.makedirs(os.path.join(yolo_dir, "labels", "train"), exist_ok=True)
        os.makedirs(os.path.join(yolo_dir, "labels", "val"), exist_ok=True)
        
        # Create dataset YAML file
        dataset_yaml = {
            'path': yolo_dir,
            'train': 'images/train',
            'val': 'images/val',
            'nc': 1,  # number of classes (person)
            'names': ['person']
        }
        
        with open(os.path.join(yolo_dir, 'dataset.yaml'), 'w') as f:
            yaml.dump(dataset_yaml, f, default_flow_style=False)
        
        return os.path.join(yolo_dir, 'dataset.yaml')
    
    def train(self, dataset_yaml, epochs=100, batch_size=16, imgsz=640):
        """
        Train YOLO model on custom dataset
        
        Args:
            dataset_yaml (str): Path to dataset YAML file
            epochs (int): Number of training epochs
            batch_size (int): Batch size
            imgsz (int): Input image size
            
        Returns:
            dict: Training results
        """
        print(f"YOLO: Training YOLO{self.model_size} model...")
        
        # Training parameters
        results = self.model.train(
            data=dataset_yaml,
            epochs=epochs,
            batch=batch_size,
            imgsz=imgsz,
            device=self.device,
            patience=20,
            save=True,
            project='data/models',
            name=f'yolo_pedestrian_{self.model_size}'
        )
        
        # Extract training metrics
        if hasattr(results, 'results_dict'):
            self.training_history['best_mAP'] = results.results_dict.get('metrics/mAP50(B)', 0.0)
        
        print("YOLO: YOLO training completed!")
        return results
    
    def predict(self, images, conf_threshold=0.5, iou_threshold=0.45):
        """
        Make predictions on images
        
        Args:
            images (list or np.ndarray): Input images
            conf_threshold (float): Confidence threshold
            iou_threshold (float): IoU threshold for NMS
            
        Returns:
            list: List of detection results
        """
        print("YOLO: Making YOLO predictions...")
        
        # Run inference
        results = self.model(
            images,
            conf=conf_threshold,
            iou=iou_threshold,
            device=self.device
        )
        
        return results
    
    def detect_pedestrians(self, image, conf_threshold=0.5, iou_threshold=0.45):
        """
        Detect pedestrians in a single image
        
        Args:
            image (np.ndarray): Input image
            conf_threshold (float): Confidence threshold
            iou_threshold (float): IoU threshold for NMS
            
        Returns:
            list: List of detected pedestrians with bounding boxes and confidence scores
        """
        # Run inference
        results = self.predict([image], conf_threshold, iou_threshold)
        
        detections = []
        
        if len(results) > 0:
            result = results[0]
            
            # Extract detections for person class (class 0 in COCO)
            if result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
                confidences = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy()
                
                for box, conf, class_id in zip(boxes, confidences, class_ids):
                    if int(class_id) == 0:  # person class
                        detections.append({
                            'bbox': tuple(box),
                            'confidence': float(conf),
                            'class': 'person',
                            'class_id': int(class_id)
                        })
        
        return detections
    
    def evaluate(self, test_images, test_labels, conf_threshold=0.5):
        """
        Evaluate YOLO model performance
        
        Args:
            test_images (list): List of test images
            test_labels (list): List of ground truth labels
            conf_threshold (float): Confidence threshold
            
        Returns:
            dict: Evaluation metrics
        """
        print("YOLO: Evaluating YOLO model...")
        start_time = time.time()
        
        all_predictions = []
        all_ground_truth = []
        
        for i, (image, gt_label) in enumerate(tqdm(zip(test_images, test_labels), 
                                                 total=len(test_images), 
                                                 desc="Evaluating")):
            # Detect pedestrians
            detections = self.detect_pedestrians(image, conf_threshold)
            
            # Convert to binary classification (pedestrian detected or not)
            prediction = 1 if len(detections) > 0 else 0
            all_predictions.append(prediction)
            all_ground_truth.append(gt_label)
        
        # Calculate metrics
        accuracy = accuracy_score(all_ground_truth, all_predictions)
        
        # Classification report
        report = classification_report(all_ground_truth, all_predictions, output_dict=True)
        
        # Confusion matrix
        cm = confusion_matrix(all_ground_truth, all_predictions)
        
        inference_time = time.time() - start_time
        
        results = {
            'accuracy': accuracy,
            'precision': report['weighted avg']['precision'],
            'recall': report['weighted avg']['recall'],
            'f1_score': report['weighted avg']['f1-score'],
            'confusion_matrix': cm,
            'classification_report': report,
            'inference_time': inference_time,
            'avg_inference_time_per_image': inference_time / len(test_images)
        }
        
        print(f"YOLO: Accuracy: {accuracy:.4f}")
        print(f"YOLO: Precision: {results['precision']:.4f}")
        print(f"YOLO: Recall: {results['recall']:.4f}")
        print(f"YOLO: F1-Score: {results['f1_score']:.4f}")
        print(f"YOLO: Average inference time per image: {results['avg_inference_time_per_image']:.4f} seconds")
        
        return results
    
    def visualize_detections(self, image, detections, save_path=None):
        """
        Visualize pedestrian detections on image
        
        Args:
            image (np.ndarray): Input image
            detections (list): List of detections
            save_path (str): Path to save visualization
            
        Returns:
            np.ndarray: Image with detections drawn
        """
        img_vis = image.copy()
        
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            confidence = detection['confidence']
            
            # Convert to integers for drawing
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Draw bounding box
            cv2.rectangle(img_vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw confidence score
            cv2.putText(img_vis, f"Person: {confidence:.2f}", (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # If save_path is provided, save the image
        if save_path:
            cv2.imwrite(save_path, img_vis)
        
        # Return the image with detections drawn
        return img_vis
    
    def plot_confusion_matrix(self, cm, save_path=None):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['No Pedestrian', 'Pedestrian'],
                   yticklabels=['No Pedestrian', 'Pedestrian'])
        plt.title('Confusion Matrix - YOLO')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def real_time_detection(self, video_source=0, conf_threshold=0.5):
        """
        Real-time pedestrian detection from video stream
        
        Args:
            video_source (int or str): Video source (0 for webcam, or video file path)
            conf_threshold (float): Confidence threshold
        """
        print("YOLO: Starting real-time pedestrian detection...")
        print("YOLO: Press 'q' to quit")
        
        # Open video capture
        cap = cv2.VideoCapture(video_source)
        
        if not cap.isOpened():
            print("YOLO: Error: Could not open video source")
            return
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect pedestrians
            detections = self.detect_pedestrians(frame, conf_threshold)
            
            # Draw detections
            for detection in detections:
                x1, y1, x2, y2 = detection['bbox']
                confidence = detection['confidence']
                
                # Convert to integers for drawing
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw confidence score
                cv2.putText(frame, f"Person: {confidence:.2f}", (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Display frame
            cv2.imshow('YOLO Pedestrian Detection', frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    def save_model(self, model_path):
        """Save the trained model"""
        # YOLO models are automatically saved during training
        # This method can be used to copy the best model to a specific location
        best_model_path = f"data/models/yolo_pedestrian_{self.model_size}/weights/best.pt"
        
        if os.path.exists(best_model_path):
            import shutil
            shutil.copy2(best_model_path, model_path)
            print(f"YOLO: Best model saved to {model_path}")
        else:
            print("YOLO: No trained model found. Use train() method first.")
    
    def load_model(self, model_path):
        """Load a trained model"""
        try:
            if os.path.exists(model_path):
                # Check if the file is valid
                file_size = os.path.getsize(model_path)
                if file_size == 0:
                    print(f"YOLO: Model file is empty: {model_path}")
                    return
                
                # Try to load the model info first
                try:
                    model_info = torch.load(model_path, map_location='cpu')
                    if isinstance(model_info, dict) and 'model_type' in model_info:
                        # This is our custom model info format
                        print(f"YOLO: Loading YOLO model info: {model_info}")
                        # Use pretrained model with specified size
                        model_size = model_info.get('model_size', 'n')
                        self.model = YOLO(f'yolov5{model_size}.pt')
                        self.model.to(self.device)
                        print(f"YOLO: Pretrained YOLO model loaded (size: {model_size})")
                        return
                except:
                    pass
                
                # Try to load as direct YOLO model
                self.model = YOLO(model_path)
                self.model.to(self.device)
                print(f"YOLO: Model loaded from {model_path}")
            else:
                print(f"YOLO: Model file not found: {model_path}")
                # Fallback to pretrained model
                print("Falling back to pretrained YOLO model...")
                self.model = YOLO('yolov5n.pt')
                self.model.to(self.device)
        except Exception as e:
            print(f"YOLO: Error loading YOLO model: {str(e)}")
            # Fallback to pretrained model
            try:
                print("YOLO: Falling back to pretrained YOLO model...")
                self.model = YOLO('yolov5n.pt')
                self.model.to(self.device)
                print("YOLO: Pretrained YOLO model loaded successfully")
            except Exception as e2:
                print(f"YOLO: Failed to load even pretrained model: {str(e2)}")
                raise

class YOLOCustomTrainer:
    """Custom YOLO trainer for pedestrian detection"""
    
    def __init__(self, model_size='n'):
        self.model_size = model_size
        self.model = YOLO(f'yolov5{model_size}.pt')
    
    def create_dataset_config(self, train_path, val_path, output_path):
        """
        Create YOLO dataset configuration
        
        Args:
            train_path (str): Path to training images
            val_path (str): Path to validation images
            output_path (str): Output path for config
        """
        config = {
            'path': os.path.dirname(output_path),
            'train': train_path,
            'val': val_path,
            'nc': 1,  # number of classes
            'names': ['person']
        }
        
        with open(output_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        return output_path
    
    def train_custom_model(self, dataset_config, epochs=100, batch_size=16):
        """
        Train custom YOLO model
        
        Args:
            dataset_config (str): Path to dataset configuration
            epochs (int): Number of epochs
            batch_size (int): Batch size
        """
        results = self.model.train(
            data=dataset_config,
            epochs=epochs,
            batch=batch_size,
            imgsz=640,
            patience=20,
            save=True,
            project='data/models',
            name=f'custom_yolo_pedestrian_{self.model_size}'
        )
        
        return results

if __name__ == "__main__":
    # Example usage
    from data_preprocessing import PedestrianDataPreprocessor
    
    # Initialize YOLO detector
    yolo_detector = YOLOPedestrianDetector(model_size='n')
    
    # For demonstration, we'll use the pretrained model
    # In a real scenario, you would train on your custom dataset
    
    # Load some test images
    preprocessor = PedestrianDataPreprocessor()
    df = preprocessor.load_inria_dataset()
    dataset = preprocessor.prepare_dataset(df, target_size=(640, 640), augment=False)
    
    # Test on a few images
    test_images = dataset['X_test'][:10]
    test_labels = dataset['y_test'][:10]
    
    # Evaluate model
    evaluation_results = yolo_detector.evaluate(test_images, test_labels)
    
    # Plot confusion matrix
    yolo_detector.plot_confusion_matrix(evaluation_results['confusion_matrix'])
    
    # Test detection on a sample image
    if len(test_images) > 0:
        sample_image = (test_images[0] * 255).astype(np.uint8)
        detections = yolo_detector.detect_pedestrians(sample_image)
        yolo_detector.visualize_detections(sample_image, detections)
    
    print("YOLO: YOLO evaluation completed!")
