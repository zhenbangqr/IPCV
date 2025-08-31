"""
Main Script for Pedestrian Detection Project
Orchestrates data preprocessing, model training, evaluation, and comparison
"""

import os
import sys
import argparse
import time
from datetime import datetime

# Add src to path
sys.path.append('src')

from data_preprocessing import PedestrianDataPreprocessor
from hog_svm import HOGSVMDetector
from cnn_model import CNNDetector
from yolo_detection import YOLOPedestrianDetector
from evaluation import ModelEvaluator, PerformanceAnalyzer

def setup_directories():
    """Create necessary directories"""
    directories = [
        'data',
        'data/raw',
        'data/processed',
        'data/models',
        'reports',
        'notebooks'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")

def run_data_preprocessing(dataset_name='inria'):
    """Run data preprocessing pipeline"""
    print("\n" + "="*60)
    print("DATA PREPROCESSING")
    print("="*60)
    
    # Initialize preprocessor
    preprocessor = PedestrianDataPreprocessor()
    
    # Load dataset based on name
    if dataset_name == 'pascal_voc':
        print(f"Loading {dataset_name.upper()} dataset...")
        dataset = preprocessor.load_pascal_voc_dataset()
        if dataset is None:
            print("❌ Failed to load PASCAL VOC dataset")
            return None
    else:
        print(f"Loading {dataset_name.upper()} dataset...")
        df = preprocessor.load_inria_dataset()
        print(f"Loaded dataset with {len(df)} samples")
        
        # Prepare dataset
        dataset = preprocessor.prepare_dataset(
            df, 
            target_size=(64, 128), 
            augment=True,
            test_size=0.2
        )
    
    # Visualize samples
    preprocessor.visualize_samples(
        dataset['X_train'], 
        dataset['y_train'],
        save_path="data/processed/sample_visualization.png"
    )
    
    return dataset

def train_hog_svm(dataset):
    """Train HOG + SVM model"""
    print("\n" + "="*60)
    print("TRAINING HOG + SVM MODEL")
    print("="*60)
    
    # Initialize model
    hog_svm = HOGSVMDetector()
    
    # Train model
    training_results = hog_svm.train(
        dataset['X_train'], 
        dataset['y_train'],
        optimize_hyperparameters=False
    )
    
    # Evaluate model
    evaluation_results = hog_svm.evaluate(dataset['X_test'], dataset['y_test'])
    
    # Plot confusion matrix
    hog_svm.plot_confusion_matrix(
        evaluation_results['confusion_matrix'],
        save_path="reports/hog_svm_confusion_matrix.png"
    )
    
    # Save model
    hog_svm.save_model("data/models/hog_svm_model.pkl")
    
    return hog_svm, evaluation_results

def train_cnn(dataset):
    """Train CNN model"""
    print("\n" + "="*60)
    print("TRAINING CNN MODEL")
    print("="*60)
    
    from sklearn.model_selection import train_test_split
    
    # Split validation set
    X_train, X_val, y_train, y_val = train_test_split(
        dataset['X_train'], dataset['y_train'], 
        test_size=0.2, random_state=42, stratify=dataset['y_train']
    )
    
    # Initialize model
    cnn_detector = CNNDetector(model_type='custom')
    
    # Prepare data loaders
    train_loader, val_loader = cnn_detector.prepare_data(
        X_train, y_train, X_val, y_val, batch_size=32
    )
    
    # Train model
    training_results = cnn_detector.train(
        train_loader, val_loader, epochs=30, learning_rate=0.001
    )
    
    # Evaluate model
    evaluation_results = cnn_detector.evaluate(dataset['X_test'], dataset['y_test'])
    
    # Plot training history
    cnn_detector.plot_training_history(
        save_path="reports/cnn_training_history.png"
    )
    
    # Plot confusion matrix
    cnn_detector.plot_confusion_matrix(
        evaluation_results['confusion_matrix'],
        save_path="reports/cnn_confusion_matrix.png"
    )
    
    # Save model
    cnn_detector.save_model("data/models/cnn_model.pth")
    
    return cnn_detector, evaluation_results

def train_yolo(dataset):
    """Train YOLO model"""
    print("\n" + "="*60)
    print("TRAINING YOLO MODEL")
    print("="*60)
    
    # Initialize model
    yolo_detector = YOLOPedestrianDetector(model_size='n')
    
    # For demonstration, we'll use the pretrained model
    # In a real scenario, you would prepare YOLO dataset and train
    print("Using pretrained YOLO model for demonstration")
    
    # Evaluate on test data
    test_images = dataset['X_test'][:50]  # Use subset for YOLO
    test_labels = dataset['y_test'][:50]
    
    evaluation_results = yolo_detector.evaluate(test_images, test_labels)
    
    # Plot confusion matrix
    yolo_detector.plot_confusion_matrix(
        evaluation_results['confusion_matrix'],
        save_path="reports/yolo_confusion_matrix.png"
    )
    
    return yolo_detector, evaluation_results

def compare_models(models_dict, dataset):
    """Compare all models"""
    print("\n" + "="*60)
    print("MODEL COMPARISON")
    print("="*60)
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Compare models
    results = evaluator.compare_models(
        models_dict, 
        dataset['X_test'], 
        dataset['y_test']
    )
    
    # Generate comparison plots
    evaluator.plot_comparison(save_path="reports/model_comparison.png")
    evaluator.plot_confusion_matrices(save_path="reports/all_confusion_matrices.png")
    
    # Generate comprehensive report
    evaluator.generate_report("reports")
    
    # Print summary
    evaluator.print_summary()
    
    return results

def analyze_performance(models_dict, dataset):
    """Analyze computational performance"""
    print("\n" + "="*60)
    print("PERFORMANCE ANALYSIS")
    print("="*60)
    
    # Initialize analyzer
    analyzer = PerformanceAnalyzer()
    
    # Analyze computational complexity
    complexity_data = analyzer.analyze_computational_complexity(
        models_dict, dataset['X_test']
    )
    
    print("\nComputational Complexity Analysis:")
    for model_name, data in complexity_data.items():
        print(f"{model_name}:")
        print(f"  Mean time: {data['mean_time']:.4f}s")
        print(f"  Std time: {data['std_time']:.4f}s")
        print(f"  Min time: {data['min_time']:.4f}s")
        print(f"  Max time: {data['max_time']:.4f}s")
    
    return complexity_data

def create_demo_visualization(models_dict, dataset):
    """Create demo visualization with sample images"""
    print("\n" + "="*60)
    print("DEMO VISUALIZATION")
    print("="*60)
    
    import matplotlib.pyplot as plt
    import numpy as np
    
    # Select sample images
    sample_indices = np.random.choice(len(dataset['X_test']), 4, replace=False)
    sample_images = dataset['X_test'][sample_indices]
    sample_labels = dataset['y_test'][sample_indices]
    
    fig, axes = plt.subplots(4, len(models_dict) + 1, figsize=(15, 12))
    
    for i, idx in enumerate(sample_indices):
        # Original image
        axes[i, 0].imshow(sample_images[i])
        axes[i, 0].set_title(f"Original (Label: {sample_labels[i]})")
        axes[i, 0].axis('off')
        
        # Model predictions
        for j, (model_name, model) in enumerate(models_dict.items(), 1):
            try:
                if hasattr(model, 'detect_pedestrians'):
                    # For detection models
                    detections = model.detect_pedestrians(sample_images[i])
                    axes[i, j].imshow(sample_images[i])
                    axes[i, j].set_title(f"{model_name}\n({len(detections)} detections)")
                else:
                    # For classification models
                    predictions, probabilities = model.predict([sample_images[i]])
                    pred_label = predictions[0]
                    confidence = probabilities[0][pred_label]
                    axes[i, j].imshow(sample_images[i])
                    axes[i, j].set_title(f"{model_name}\nPred: {pred_label} ({confidence:.2f})")
            except Exception as e:
                axes[i, j].imshow(sample_images[i])
                axes[i, j].set_title(f"{model_name}\nError")
                print(f"Error with {model_name}: {e}")
            
            axes[i, j].axis('off')
    
    plt.tight_layout()
    plt.savefig("reports/demo_visualization.png", dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(description='Pedestrian Detection Project')
    parser.add_argument('--skip-preprocessing', action='store_true', 
                       help='Skip data preprocessing')
    parser.add_argument('--skip-training', action='store_true', 
                       help='Skip model training')
    parser.add_argument('--skip-evaluation', action='store_true', 
                       help='Skip model evaluation')
    parser.add_argument('--demo', action='store_true', 
                       help='Run demo visualization')
    parser.add_argument('--dataset', type=str, default='inria',
                       choices=['inria', 'pascal_voc', 'citypersons'],
                       help='Dataset to use for training')
    
    args = parser.parse_args()
    
    print("PEDESTRIAN DETECTION PROJECT")
    print("="*60)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Setup directories
    setup_directories()
    
    # Data preprocessing
    if not args.skip_preprocessing:
        dataset = run_data_preprocessing(args.dataset)
    else:
        print("Skipping data preprocessing...")
        # Load existing dataset
        try:
            import numpy as np
            dataset = {
                'X_train': np.load('data/processed/X_train.npy'),
                'X_test': np.load('data/processed/X_test.npy'),
                'y_train': np.load('data/processed/y_train.npy'),
                'y_test': np.load('data/processed/y_test.npy')
            }
        except FileNotFoundError:
            print("Error: No preprocessed data found. Run without --skip-preprocessing first.")
            return
    
    # Model training
    models_dict = {}
    if not args.skip_training:
        # Train HOG + SVM
        hog_svm, hog_results = train_hog_svm(dataset)
        models_dict['HOG + SVM'] = hog_svm
        
        # Train CNN
        cnn, cnn_results = train_cnn(dataset)
        models_dict['CNN'] = cnn
        
        # Train YOLO
        yolo, yolo_results = train_yolo(dataset)
        models_dict['YOLO'] = yolo
    else:
        print("Skipping model training...")
        # Load existing models
        try:
            hog_svm = HOGSVMDetector()
            hog_svm.load_model("data/models/hog_svm_model.pkl")
            models_dict['HOG + SVM'] = hog_svm
            
            cnn = CNNDetector(model_type='custom')
            cnn.load_model("data/models/cnn_model.pth")
            models_dict['CNN'] = cnn
            
            yolo = YOLOPedestrianDetector(model_size='n')
            models_dict['YOLO'] = yolo
        except FileNotFoundError:
            print("Error: No trained models found. Run without --skip-training first.")
            return
    
    # Model evaluation and comparison
    if not args.skip_evaluation:
        comparison_results = compare_models(models_dict, dataset)
        performance_data = analyze_performance(models_dict, dataset)
    
    # Demo visualization
    if args.demo:
        create_demo_visualization(models_dict, dataset)
    
    print("\n" + "="*60)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\nGenerated files:")
    print("- Models: data/models/")
    print("- Reports: reports/")
    print("- Processed data: data/processed/")
    print("\nTo view results, check the reports directory for detailed analysis.")

if __name__ == "__main__":
    main()
