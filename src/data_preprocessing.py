"""
Data Preprocessing Module for Pedestrian Detection
Handles image resizing, normalization, augmentation, and label encoding
"""

import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import albumentations as A
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
import pickle
import json
import xml.etree.ElementTree as ET
from pathlib import Path

class PedestrianDataPreprocessor:
    def __init__(self, data_dir="data", output_dir="data/processed"):
        """
        Initialize the data preprocessor
        
        Args:
            data_dir (str): Directory containing raw data
            output_dir (str): Directory to save processed data
        """
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.label_encoder = LabelEncoder()
        
        # Create output directories
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "images"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "labels"), exist_ok=True)
        
        # Define augmentation pipeline
        self.augmentation_pipeline = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.3),
            A.RandomGamma(p=0.3),
            A.GaussNoise(p=0.2),
            A.RandomRotate90(p=0.3),
            A.Affine(
                translate_percent=(-0.1, 0.1),  # shift_limit equivalent
                scale=(0.9, 1.1),              # scale_limit equivalent  
                rotate=(-10, 10),              # rotate_limit equivalent
                p=0.3
            ),
        ])
        
    def load_inria_dataset(self):
        """
        Load INRIA Person Dataset
        Returns: DataFrame with image paths and labels
        """
        print("Loading INRIA Person Dataset...")
        
        # Simulate dataset structure (in real scenario, you would download the actual dataset)
        data = []
        
        # Positive samples (pedestrians)
        pos_dir = os.path.join(self.data_dir, "raw", "pos")
        if os.path.exists(pos_dir):
            for img_file in os.listdir(pos_dir):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    data.append({
                        'image_path': os.path.join(pos_dir, img_file),
                        'label': 'pedestrian',
                        'class_id': 1
                    })
        
        # Negative samples (non-pedestrians)
        neg_dir = os.path.join(self.data_dir, "raw", "neg")
        if os.path.exists(neg_dir):
            for img_file in os.listdir(neg_dir):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    data.append({
                        'image_path': os.path.join(neg_dir, img_file),
                        'label': 'non_pedestrian',
                        'class_id': 0
                    })
        
        # If no real data exists, create synthetic data for demonstration
        if not data:
            print("No real dataset found. Creating synthetic data for demonstration...")
            data = self._create_synthetic_data()
        
        return pd.DataFrame(data)
    
    def load_dataset(self, dataset_name='inria'):
        """
        Load different datasets based on name
        
        Args:
            dataset_name (str): Name of dataset to load ('inria', 'pascal_voc', 'citypersons')
            
        Returns:
            DataFrame or dict: Dataset in appropriate format
        """
        if dataset_name == 'inria':
            return self.load_inria_dataset()
        elif dataset_name == 'pascal_voc':
            return self.load_pascal_voc_dataset()
        elif dataset_name == 'citypersons':
            return self.load_citypersons_dataset()
        else:
            print(f"Unknown dataset: {dataset_name}")
            print("Available datasets: inria, pascal_voc, citypersons")
            return None
    
    def load_citypersons_dataset(self):
        """
        Load CityPersons dataset (placeholder for future implementation)
        """
        print("CityPersons dataset loading not yet implemented")
        print("Please use PASCAL VOC or INRIA for now")
        return None
    
    def load_pascal_voc_dataset(self, voc_dir="data/raw/pascal_voc/VOC2012"):
        """
        Load PASCAL VOC dataset for pedestrian detection
        Focuses on 'person' class annotations
        
        Args:
            voc_dir (str): Path to PASCAL VOC dataset
            
        Returns:
            dict: Dictionary containing train/test splits with images and labels
        """
        print("Loading PASCAL VOC Dataset...")
        
        voc_path = Path(voc_dir)
        if not voc_path.exists():
            print(f"❌ PASCAL VOC directory not found: {voc_dir}")
            print("Please ensure your dataset is in the correct location")
            return None
        
        # Check required directories
        annotations_dir = voc_path / "Annotations"
        images_dir = voc_path / "JPEGImages"
        imagesets_dir = voc_path / "ImageSets" / "Main"
        
        if not all([annotations_dir.exists(), images_dir.exists(), imagesets_dir.exists()]):
            print("❌ Missing required PASCAL VOC directories")
            print(f"Expected: {voc_dir}/Annotations/, {voc_dir}/JPEGImages/, {voc_dir}/ImageSets/Main/")
            return None
        
        # Load train/val splits
        train_list = self._load_imageset_list(imagesets_dir / "person_train.txt")
        val_list = self._load_imageset_list(imagesets_dir / "person_val.txt")
        
        if not train_list and not val_list:
            print("❌ No train/val splits found")
            return None
        
        print(f"✅ Found {len(train_list)} training images")
        print(f"✅ Found {len(val_list)} validation images")
        
        # Process images and annotations
        train_data = self._process_pascal_voc_images(train_list, annotations_dir, images_dir)
        val_data = self._process_pascal_voc_images(val_list, annotations_dir, images_dir)
        
        # Convert to numpy arrays
        X_train = np.array([item['image'] for item in train_data])
        y_train = np.array([item['label'] for item in train_data])
        X_val = np.array([item['image'] for item in val_data])
        y_val = np.array([item['label'] for item in val_data])
        
        return {
            'X_train': X_train,
            'X_test': X_val,  # Use validation as test
            'y_train': y_train,
            'y_test': y_val
        }
    
    def _load_imageset_list(self, file_path):
        """Load image list from PASCAL VOC ImageSets"""
        if not file_path.exists():
            return []
        
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        # Load both positive and negative examples
        positive_list = []
        negative_list = []
        
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 2:
                image_id = parts[0]
                has_person = int(parts[1]) == 1  # 1 means contains person
                if has_person:
                    positive_list.append(image_id)
                else:
                    negative_list.append(image_id)
        
        # Balance the dataset - use all positive samples and sample negative samples
        if len(negative_list) > len(positive_list):
            # Sample negative examples to balance the dataset
            import random
            random.seed(42)  # For reproducibility
            negative_list = random.sample(negative_list, len(positive_list))
        
        # Combine positive and negative samples
        image_list = positive_list + negative_list
        random.shuffle(image_list)  # Shuffle the combined list
        
        return image_list
    
    def _process_pascal_voc_images(self, image_list, annotations_dir, images_dir, target_size=(64, 128)):
        """
        Process PASCAL VOC images and annotations
        
        Args:
            image_list (list): List of image IDs
            annotations_dir (Path): Path to annotations directory
            images_dir (Path): Path to images directory
            target_size (tuple): Target image size (width, height)
            
        Returns:
            list: List of dictionaries with processed images and labels
        """
        processed_data = []
        
        for image_id in tqdm(image_list, desc="Processing PASCAL VOC images"):
            # Load image
            image_path = images_dir / f"{image_id}.jpg"
            if not image_path.exists():
                continue
            
            # Load annotation
            annotation_path = annotations_dir / f"{image_id}.xml"
            if not annotation_path.exists():
                continue
            
            # Parse annotation to get person bounding boxes
            person_boxes = self._parse_pascal_voc_annotation(annotation_path)
            
            # Load and resize image
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            
            # Resize image
            image = cv2.resize(image, target_size)
            
            # Determine label based on whether person is detected
            if person_boxes:
                # Positive sample: image contains at least one person
                label = 1
            else:
                # Negative sample: image contains no persons
                label = 0
            
            processed_data.append({
                'image': image,
                'label': label,
                'image_id': image_id,
                'boxes': person_boxes
            })
        
        return processed_data
    
    def _parse_pascal_voc_annotation(self, annotation_path):
        """
        Parse PASCAL VOC XML annotation file to extract person bounding boxes
        
        Args:
            annotation_path (Path): Path to XML annotation file
            
        Returns:
            list: List of bounding boxes [(x1, y1, x2, y2), ...]
        """
        try:
            tree = ET.parse(annotation_path)
            root = tree.getroot()
            
            person_boxes = []
            
            for obj in root.findall('object'):
                name = obj.find('name').text
                if name.lower() == 'person':
                    bbox = obj.find('bndbox')
                    x1 = int(bbox.find('xmin').text)
                    y1 = int(bbox.find('ymin').text)
                    x2 = int(bbox.find('xmax').text)
                    y2 = int(bbox.find('ymax').text)
                    person_boxes.append((x1, y1, x2, y2))
            
            return person_boxes
            
        except Exception as e:
            print(f"Error parsing annotation {annotation_path}: {e}")
            return []
    
    def _create_synthetic_data(self):
        """Create synthetic pedestrian data for demonstration"""
        data = []
        
        # Create synthetic positive samples
        for i in range(100):
            # Create a simple synthetic pedestrian image
            img = np.random.randint(0, 255, (64, 128, 3), dtype=np.uint8)
            # Add some structure to simulate a person
            img[20:60, 40:88, :] = np.random.randint(100, 200, (40, 48, 3), dtype=np.uint8)
            
            img_path = os.path.join(self.output_dir, "images", f"synth_pedestrian_{i:04d}.jpg")
            cv2.imwrite(img_path, img)
            
            data.append({
                'image_path': img_path,
                'label': 'pedestrian',
                'class_id': 1
            })
        
        # Create synthetic negative samples
        for i in range(100):
            # Create random non-pedestrian images
            img = np.random.randint(0, 255, (64, 128, 3), dtype=np.uint8)
            
            img_path = os.path.join(self.output_dir, "images", f"synth_non_pedestrian_{i:04d}.jpg")
            cv2.imwrite(img_path, img)
            
            data.append({
                'image_path': img_path,
                'label': 'non_pedestrian',
                'class_id': 0
            })
        
        return data
    
    def preprocess_image(self, image_path, target_size=(64, 128), normalize=True):
        """
        Preprocess a single image
        
        Args:
            image_path (str): Path to the image
            target_size (tuple): Target size (height, width)
            normalize (bool): Whether to normalize pixel values
            
        Returns:
            np.ndarray: Preprocessed image
        """
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Convert BGR to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Resize image
            image = cv2.resize(image, (target_size[1], target_size[0]))
            
            # Normalize pixel values
            if normalize:
                image = image.astype(np.float32) / 255.0
            
            return image
            
        except Exception as e:
            print(f"Error preprocessing image {image_path}: {e}")
            return None
    
    def augment_image(self, image, label):
        """
        Apply data augmentation to an image
        
        Args:
            image (np.ndarray): Input image
            label (int): Image label
            
        Returns:
            list: List of augmented images and labels
        """
        augmented_data = []
        
        # Apply augmentation pipeline
        augmented = self.augmentation_pipeline(image=image)
        augmented_image = augmented['image']
        
        augmented_data.append((augmented_image, label))
        
        return augmented_data
    
    def create_sliding_windows(self, image, window_size=(64, 128), stride=32):
        """
        Create sliding windows for object detection
        
        Args:
            image (np.ndarray): Input image
            window_size (tuple): Size of sliding window
            stride (int): Stride for sliding window
            
        Returns:
            list: List of window patches
        """
        windows = []
        h, w = image.shape[:2]
        window_h, window_w = window_size
        
        for y in range(0, h - window_h + 1, stride):
            for x in range(0, w - window_w + 1, stride):
                window = image[y:y + window_h, x:x + window_w]
                windows.append({
                    'patch': window,
                    'position': (x, y, x + window_w, y + window_h)
                })
        
        return windows
    
    def prepare_dataset(self, df, target_size=(64, 128), augment=True, test_size=0.2):
        """
        Prepare the complete dataset for training
        
        Args:
            df (DataFrame): DataFrame with image paths and labels
            target_size (tuple): Target image size
            augment (bool): Whether to apply data augmentation
            test_size (float): Fraction of data for testing
            
        Returns:
            dict: Dictionary containing train/test splits
        """
        print("Preparing dataset...")
        
        images = []
        labels = []
        
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing images"):
            image = self.preprocess_image(row['image_path'], target_size)
            if image is not None:
                images.append(image)
                labels.append(row['class_id'])
                
                # Apply augmentation for positive samples
                if augment and row['class_id'] == 1:
                    augmented_data = self.augment_image(image, row['class_id'])
                    for aug_img, aug_label in augmented_data:
                        images.append(aug_img)
                        labels.append(aug_label)
        
        # Convert to numpy arrays
        X = np.array(images)
        y = np.array(labels)
        
        # Split into train and test sets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Save processed data
        np.save(os.path.join(self.output_dir, "X_train.npy"), X_train)
        np.save(os.path.join(self.output_dir, "X_test.npy"), X_test)
        np.save(os.path.join(self.output_dir, "y_train.npy"), y_train)
        np.save(os.path.join(self.output_dir, "y_test.npy"), y_test)
        
        # Save metadata
        metadata = {
            'target_size': target_size,
            'num_classes': len(np.unique(y)),
            'class_names': ['non_pedestrian', 'pedestrian'],
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'augmentation_applied': augment
        }
        
        with open(os.path.join(self.output_dir, "metadata.json"), 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Dataset prepared successfully!")
        print(f"Training samples: {len(X_train)}")
        print(f"Testing samples: {len(X_test)}")
        print(f"Image shape: {X_train.shape[1:]}")
        
        return {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'metadata': metadata
        }
    
    def visualize_samples(self, X, y, num_samples=8, save_path=None):
        """
        Visualize sample images from the dataset
        
        Args:
            X (np.ndarray): Images array
            y (np.ndarray): Labels array
            num_samples (int): Number of samples to visualize
            save_path (str): Path to save the visualization
        """
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.ravel()
        
        class_names = ['Non-Pedestrian', 'Pedestrian']
        
        for i in range(num_samples):
            idx = np.random.randint(0, len(X))
            axes[i].imshow(X[idx])
            axes[i].set_title(f"{class_names[y[idx]]}")
            axes[i].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def create_yolo_annotations(self, df, output_dir):
        """
        Create YOLO format annotations for object detection
        
        Args:
            df (DataFrame): DataFrame with image paths and labels
            output_dir (str): Output directory for annotations
        """
        print("Creating YOLO annotations...")
        
        os.makedirs(output_dir, exist_ok=True)
        
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Creating annotations"):
            # For demonstration, create simple bounding box annotations
            # In real scenario, you would have actual bounding box coordinates
            
            img_name = os.path.splitext(os.path.basename(row['image_path']))[0]
            annotation_path = os.path.join(output_dir, f"{img_name}.txt")
            
            # Create a simple bounding box (center of image)
            # Format: class_id center_x center_y width height (normalized)
            with open(annotation_path, 'w') as f:
                if row['class_id'] == 1:  # pedestrian
                    # Place bounding box in center of image
                    f.write("0 0.5 0.5 0.8 0.9\n")  # class_id=0 for person in YOLO

if __name__ == "__main__":
    # Example usage
    preprocessor = PedestrianDataPreprocessor()
    
    # Load dataset
    df = preprocessor.load_inria_dataset()
    
    # Prepare dataset
    dataset = preprocessor.prepare_dataset(df, target_size=(64, 128), augment=True)
    
    # Visualize samples
    preprocessor.visualize_samples(
        dataset['X_train'], 
        dataset['y_train'], 
        save_path="data/processed/sample_visualization.png"
    )
    
    print("Data preprocessing completed!")
