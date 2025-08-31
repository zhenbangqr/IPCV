"""
HOG + SVM Pedestrian Detection
Traditional machine learning approach using Histogram of Oriented Gradients and Support Vector Machine
"""

import cv2
import numpy as np
import joblib
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import GridSearchCV, cross_val_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import time
import os

class HOGSVMDetector:
    def __init__(self, hog_params=None, svm_params=None):
        """
        Initialize HOG + SVM detector
        
        Args:
            hog_params (dict): HOG parameters
            svm_params (dict): SVM parameters
        """
        # Default HOG parameters
        self.hog_params = hog_params or {
            'winSize': (64, 128),
            'blockSize': (16, 16),
            'blockStride': (8, 8),
            'cellSize': (8, 8),
            'nbins': 9,
            'derivAperture': 1,
            'winSigma': 4.0,
            'histogramNormType': 0,
            'L2HysThreshold': 0.2,
            'gammaCorrection': True,
            'nlevels': 64
        }
        
        # Default SVM parameters
        self.svm_params = svm_params or {
            'C': 1.0,
            'kernel': 'rbf',
            'gamma': 'scale',
            'probability': True,
            'random_state': 42
        }
        
        # Initialize HOG descriptor
        self.hog = cv2.HOGDescriptor(
            self.hog_params['winSize'],
            self.hog_params['blockSize'],
            self.hog_params['blockStride'],
            self.hog_params['cellSize'],
            self.hog_params['nbins'],
            self.hog_params['derivAperture'],
            self.hog_params['winSigma'],
            self.hog_params['histogramNormType'],
            self.hog_params['L2HysThreshold'],
            self.hog_params['gammaCorrection'],
            self.hog_params['nlevels']
        )
        
        # Initialize SVM classifier
        self.svm = SVC(**self.svm_params)
        
        # Training history
        self.training_history = {
            'hog_features_shape': None,
            'training_time': None,
            'cv_scores': None
        }
    
    def extract_hog_features(self, images):
        """
        Extract HOG features from images
        
        Args:
            images (np.ndarray): Array of images (N, H, W, C)
            
        Returns:
            np.ndarray: HOG features (N, feature_dim)
        """
        print("HOG_SVM: Extracting HOG features...")
        features = []
        
        for img in tqdm(images, desc="Extracting HOG features"):
            # Convert to uint8 if needed
            if img.dtype != np.uint8:
                img = (img * 255).astype(np.uint8)
            
            # Convert to grayscale for HOG
            if len(img.shape) == 3:
                gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            else:
                gray = img
            
            # Extract HOG features
            hog_features = self.hog.compute(gray)
            features.append(hog_features.flatten())
        
        return np.array(features)
    
    def train(self, X_train, y_train, optimize_hyperparameters=False):
        """
        Train the HOG + SVM model
        
        Args:
            X_train (np.ndarray): Training images
            y_train (np.ndarray): Training labels
            optimize_hyperparameters (bool): Whether to perform hyperparameter optimization
            
        Returns:
            dict: Training results
        """
        print("HOG_SVM: Training HOG + SVM model...")
        start_time = time.time()
        
        # Extract HOG features
        X_train_hog = self.extract_hog_features(X_train)
        self.training_history['hog_features_shape'] = X_train_hog.shape
        
        # Hyperparameter optimization
        if optimize_hyperparameters:
            print("HOG_SVM: Performing hyperparameter optimization...")
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
                'kernel': ['rbf', 'linear']
            }
            
            grid_search = GridSearchCV(
                SVC(probability=True, random_state=42),
                param_grid,
                cv=5,
                scoring='accuracy',
                n_jobs=-1,
                verbose=1
            )
            
            grid_search.fit(X_train_hog, y_train)
            self.svm = grid_search.best_estimator_
            print(f"HOG_SVM: Best parameters: {grid_search.best_params_}")
        else:
            # Train SVM with default parameters
            self.svm.fit(X_train_hog, y_train)
        
        # Cross-validation
        cv_scores = cross_val_score(self.svm, X_train_hog, y_train, cv=5)
        self.training_history['cv_scores'] = cv_scores
        
        training_time = time.time() - start_time
        self.training_history['training_time'] = training_time
        
        print(f"HOG_SVM: Training completed in {training_time:.2f} seconds")
        print(f"HOG_SVM: Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        return {
            'training_time': training_time,
            'cv_accuracy': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'hog_features_shape': X_train_hog.shape
        }
    
    def predict(self, X_test):
        """
        Predict pedestrian detection on test images
        
        Args:
            X_test (np.ndarray): Test images
            
        Returns:
            tuple: (predictions, probabilities)
        """
        print("HOG_SVM: Making predictions...")
        
        # Extract HOG features
        X_test_hog = self.extract_hog_features(X_test)
        
        # Make predictions
        predictions = self.svm.predict(X_test_hog)
        probabilities = self.svm.predict_proba(X_test_hog)
        
        return predictions, probabilities
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the model performance
        
        Args:
            X_test (np.ndarray): Test images
            y_test (np.ndarray): Test labels
            
        Returns:
            dict: Evaluation metrics
        """
        print("HOG_SVM: Evaluating model...")
        start_time = time.time()
        
        # Make predictions
        predictions, probabilities = self.predict(X_test)
        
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
        
        print(f"HOG_SVM: Accuracy: {accuracy:.4f}")
        print(f"HOG_SVM: Precision: {results['precision']:.4f}")
        print(f"HOG_SVM: Recall: {results['recall']:.4f}")
        print(f"HOG_SVM: F1-Score: {results['f1_score']:.4f}")
        print(f"HOG_SVM: Average inference time per image: {results['avg_inference_time_per_image']:.4f} seconds")
        
        return results
    
    def detect_pedestrians(self, image, window_size=None, stride=16, confidence_threshold=0.5):
        """
        Detect pedestrians in a single image using sliding window approach
        
        Args:
            image (np.ndarray): Input image
            window_size (tuple): Size of sliding window
            stride (int): Stride for sliding window
            confidence_threshold (float): Confidence threshold for detection
            
        Returns:
            list: List of detected pedestrians with bounding boxes and confidence scores
        """
        try:
            # Check if SVM model is available
            if not hasattr(self, 'svm') or self.svm is None:
                print("HOG_SVM: Error: SVM model is not available. Please train the model first.")
                return []
            
            detections = []
            h, w = image.shape[:2]
            
            # Validate image size
            if h < 64 or w < 128:
                print(f"HOG_SVM: Warning: Image too small ({w}x{h}). Minimum size should be 128x64 pixels.")
                return []
            
            if h > 2000 or w > 2000:
                print(f"HOG_SVM: Warning: Image too large ({w}x{h}). Maximum size should be 2000x2000 pixels.")
                return []
            
            # Always use the training window size to ensure feature vector consistency
            window_h, window_w = self.hog_params['winSize']
            
            # Convert to grayscale for HOG
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image
            
            # Get expected feature vector size from SVM model
            expected_features = None
            if hasattr(self.svm, 'n_features_in_'):
                expected_features = self.svm.n_features_in_
                print(f"HOG_SVM: Expected feature vector size: {expected_features}")
            
            # Test a single window first to check feature vector compatibility
            test_window = gray[0:window_h, 0:window_w]
            test_features = self.hog.compute(test_window)
            if test_features is not None:
                test_features_flat = test_features.flatten()
                print(f"HOG_SVM: Actual feature vector size: {len(test_features_flat)}")
                
                if expected_features is not None and len(test_features_flat) != expected_features:
                    print(f"HOG_SVM: Feature vector size mismatch! Expected: {expected_features}, Got: {len(test_features_flat)}")
                    print("HOG_SVM: This indicates the model was trained with different HOG parameters.")
                    print("HOG_SVM: Returning empty detections to avoid errors.")
                    return []
            
            # Sliding window approach
            for y in range(0, h - window_h + 1, stride):
                for x in range(0, w - window_w + 1, stride):
                    try:
                        # Extract window and ensure it's exactly the training size
                        window = gray[y:y + window_h, x:x + window_w]
                        
                        # Ensure window has correct size
                        if window.shape != (window_h, window_w):
                            continue
                        
                        # Extract HOG features
                        hog_features = self.hog.compute(window)
                        
                        # Ensure feature vector has correct shape
                        if hog_features is None or len(hog_features) == 0:
                            continue
                        
                        # Flatten features
                        hog_features_flat = hog_features.flatten()
                        
                        # Check if feature vector matches expected dimensions
                        if expected_features is not None and len(hog_features_flat) != expected_features:
                            # Skip this window if feature vector size doesn't match
                            continue
                        
                        # Make prediction
                        prediction = self.svm.predict([hog_features_flat])[0]
                        probability = self.svm.predict_proba([hog_features_flat])[0]
                        
                        # If pedestrian detected with high confidence
                        if prediction == 1 and probability[1] > confidence_threshold:
                            detections.append({
                                'bbox': (x, y, x + window_w, y + window_h),
                                'confidence': probability[1],
                                'class': 'pedestrian'
                            })
                    except Exception as e:
                        # Only print first few errors to avoid spam
                        if len(detections) == 0 and x < 100 and y < 100:
                            print(f"HOG_SVM: Error processing window at ({x}, {y}): {str(e)}")
                        continue
            
            return detections
            
        except Exception as e:
            print(f"HOG_SVM: Error in detect_pedestrians: {str(e)}")
            # Return empty list as fallback
            return []
    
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
            
            # Draw bounding box
            cv2.rectangle(img_vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw confidence score
            cv2.putText(img_vis, f"{confidence:.2f}", (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # If save_path is provided, save the image
        if save_path:
            cv2.imwrite(save_path, img_vis)
        
        # Return the image with detections drawn
        return img_vis
    
    def plot_confusion_matrix(self, cm, save_path=None):
        """
        Plot confusion matrix
        
        Args:
            cm (np.ndarray): Confusion matrix
            save_path (str): Path to save plot
        """
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Non-Pedestrian', 'Pedestrian'],
                   yticklabels=['Non-Pedestrian', 'Pedestrian'])
        plt.title('Confusion Matrix - HOG + SVM')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def save_model(self, model_path):
        """
        Save the trained model
        
        Args:
            model_path (str): Path to save the model
        """
        model_data = {
            'hog_params': self.hog_params,
            'svm': self.svm,
            'training_history': self.training_history
        }
        joblib.dump(model_data, model_path)
        print(f"HOG_SVM: Model saved to {model_path}")
    
    def load_model(self, model_path):
        """
        Load a trained model
        
        Args:
            model_path (str): Path to the saved model
        """
        model_data = joblib.load(model_path)
        self.hog_params = model_data['hog_params']
        self.svm = model_data['svm']
        self.training_history = model_data['training_history']
        
        # Reinitialize HOG descriptor
        self.hog = cv2.HOGDescriptor(
            self.hog_params['winSize'],
            self.hog_params['blockSize'],
            self.hog_params['blockStride'],
            self.hog_params['cellSize'],
            self.hog_params['nbins'],
            self.hog_params['derivAperture'],
            self.hog_params['winSigma'],
            self.hog_params['histogramNormType'],
            self.hog_params['L2HysThreshold'],
            self.hog_params['gammaCorrection'],
            self.hog_params['nlevels']
        )
        
        print(f"HOG_SVM: Model loaded from {model_path}")

if __name__ == "__main__":
    # Example usage
    from data_preprocessing import PedestrianDataPreprocessor
    
    # Load and preprocess data
    preprocessor = PedestrianDataPreprocessor()
    df = preprocessor.load_inria_dataset()
    dataset = preprocessor.prepare_dataset(df, target_size=(64, 128), augment=True)
    
    # Initialize and train HOG + SVM
    hog_svm = HOGSVMDetector()
    training_results = hog_svm.train(dataset['X_train'], dataset['y_train'])
    
    # Evaluate model
    evaluation_results = hog_svm.evaluate(dataset['X_test'], dataset['y_test'])
    
    # Plot confusion matrix
    hog_svm.plot_confusion_matrix(evaluation_results['confusion_matrix'])
    
    # Save model
    hog_svm.save_model("data/models/hog_svm_model.pkl")
    
    print("HOG_SVM: HOG + SVM training and evaluation completed!")
