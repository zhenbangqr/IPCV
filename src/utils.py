"""
Utility functions for Pedestrian Detection Project
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, precision_recall_curve
import pandas as pd
import json
from datetime import datetime

def download_dataset(dataset_url, output_dir="data/raw"):
    """
    Download dataset from URL
    
    Args:
        dataset_url (str): URL to download dataset from
        output_dir (str): Output directory
    """
    import requests
    import zipfile
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Downloading dataset from {dataset_url}...")
    
    # Download file
    response = requests.get(dataset_url, stream=True)
    zip_path = os.path.join(output_dir, "dataset.zip")
    
    with open(zip_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    
    # Extract zip file
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(output_dir)
    
    # Remove zip file
    os.remove(zip_path)
    
    print(f"Dataset downloaded and extracted to {output_dir}")

def plot_roc_curves(y_true_dict, y_pred_proba_dict, save_path=None):
    """
    Plot ROC curves for multiple models
    
    Args:
        y_true_dict (dict): Dictionary of true labels for each model
        y_pred_proba_dict (dict): Dictionary of predicted probabilities for each model
        save_path (str): Path to save the plot
    """
    plt.figure(figsize=(10, 8))
    
    for model_name in y_true_dict.keys():
        y_true = y_true_dict[model_name]
        y_pred_proba = y_pred_proba_dict[model_name]
        
        # Calculate ROC curve
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba[:, 1])
        roc_auc = auc(fpr, tpr)
        
        # Plot ROC curve
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.3f})')
    
    # Plot diagonal line
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves Comparison')
    plt.legend()
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def plot_precision_recall_curves(y_true_dict, y_pred_proba_dict, save_path=None):
    """
    Plot Precision-Recall curves for multiple models
    
    Args:
        y_true_dict (dict): Dictionary of true labels for each model
        y_pred_proba_dict (dict): Dictionary of predicted probabilities for each model
        save_path (str): Path to save the plot
    """
    plt.figure(figsize=(10, 8))
    
    for model_name in y_true_dict.keys():
        y_true = y_true_dict[model_name]
        y_pred_proba = y_pred_proba_dict[model_name]
        
        # Calculate Precision-Recall curve
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba[:, 1])
        pr_auc = auc(recall, precision)
        
        # Plot Precision-Recall curve
        plt.plot(recall, precision, label=f'{model_name} (AUC = {pr_auc:.3f})')
    
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves Comparison')
    plt.legend()
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def visualize_feature_importance(model, feature_names=None, top_n=20, save_path=None):
    """
    Visualize feature importance for models that support it
    
    Args:
        model: Trained model with feature_importances_ attribute
        feature_names (list): List of feature names
        top_n (int): Number of top features to show
        save_path (str): Path to save the plot
    """
    if not hasattr(model, 'feature_importances_'):
        print("Model does not support feature importance visualization")
        return
    
    # Get feature importances
    importances = model.feature_importances_
    
    # Create feature names if not provided
    if feature_names is None:
        feature_names = [f'Feature_{i}' for i in range(len(importances))]
    
    # Create DataFrame
    feature_importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    # Plot top N features
    plt.figure(figsize=(12, 8))
    top_features = feature_importance_df.head(top_n)
    
    sns.barplot(data=top_features, x='importance', y='feature')
    plt.title(f'Top {top_n} Feature Importances')
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def create_performance_table(results_dict, save_path=None):
    """
    Create a performance comparison table
    
    Args:
        results_dict (dict): Dictionary of evaluation results
        save_path (str): Path to save the table
    """
    # Extract metrics
    table_data = []
    
    for model_name, results in results_dict.items():
        table_data.append({
            'Model': model_name,
            'Accuracy': f"{results['accuracy']:.4f}",
            'Precision': f"{results['precision']:.4f}",
            'Recall': f"{results['recall']:.4f}",
            'F1-Score': f"{results['f1_score']:.4f}",
            'Inference Time (s)': f"{results.get('avg_inference_time_per_image', 0):.4f}"
        })
    
    # Create DataFrame
    df = pd.DataFrame(table_data)
    
    # Display table
    print("\nPerformance Comparison Table:")
    print("="*80)
    print(df.to_string(index=False))
    
    # Save table
    if save_path:
        df.to_csv(save_path, index=False)
        print(f"\nTable saved to {save_path}")
    
    return df

def analyze_class_distribution(y_train, y_test, class_names=None, save_path=None):
    """
    Analyze class distribution in training and test sets
    
    Args:
        y_train (np.ndarray): Training labels
        y_test (np.ndarray): Test labels
        class_names (list): List of class names
        save_path (str): Path to save the plot
    """
    if class_names is None:
        class_names = ['Non-Pedestrian', 'Pedestrian']
    
    # Count classes
    train_counts = np.bincount(y_train)
    test_counts = np.bincount(y_test)
    
    # Create plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Training set distribution
    ax1.bar(class_names, train_counts, color=['lightblue', 'lightgreen'])
    ax1.set_title('Training Set Class Distribution')
    ax1.set_ylabel('Count')
    for i, v in enumerate(train_counts):
        ax1.text(i, v + 1, str(v), ha='center')
    
    # Test set distribution
    ax2.bar(class_names, test_counts, color=['lightcoral', 'lightyellow'])
    ax2.set_title('Test Set Class Distribution')
    ax2.set_ylabel('Count')
    for i, v in enumerate(test_counts):
        ax2.text(i, v + 1, str(v), ha='center')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()
    
    # Print statistics
    print("\nClass Distribution Statistics:")
    print("="*40)
    print(f"Training set: {len(y_train)} samples")
    for i, count in enumerate(train_counts):
        print(f"  {class_names[i]}: {count} ({count/len(y_train)*100:.1f}%)")
    
    print(f"\nTest set: {len(y_test)} samples")
    for i, count in enumerate(test_counts):
        print(f"  {class_names[i]}: {count} ({count/len(y_test)*100:.1f}%)")

def save_experiment_config(config, output_dir="experiments"):
    """
    Save experiment configuration
    
    Args:
        config (dict): Experiment configuration
        output_dir (str): Output directory
    """
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    config_path = os.path.join(output_dir, f"config_{timestamp}.json")
    
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"Experiment configuration saved to {config_path}")

def load_experiment_config(config_path):
    """
    Load experiment configuration
    
    Args:
        config_path (str): Path to configuration file
        
    Returns:
        dict: Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    return config

def create_experiment_summary(results_dict, config, output_dir="experiments"):
    """
    Create experiment summary
    
    Args:
        results_dict (dict): Dictionary of results
        config (dict): Experiment configuration
        output_dir (str): Output directory
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Create summary
    summary = {
        'timestamp': timestamp,
        'configuration': config,
        'results': results_dict,
        'summary': {}
    }
    
    # Calculate summary statistics
    if results_dict:
        accuracies = [results['accuracy'] for results in results_dict.values()]
        f1_scores = [results['f1_score'] for results in results_dict.values()]
        
        summary['summary'] = {
            'best_accuracy': max(accuracies),
            'best_accuracy_model': list(results_dict.keys())[accuracies.index(max(accuracies))],
            'best_f1_score': max(f1_scores),
            'best_f1_score_model': list(results_dict.keys())[f1_scores.index(max(f1_scores))],
            'mean_accuracy': np.mean(accuracies),
            'std_accuracy': np.std(accuracies)
        }
    
    # Save summary
    summary_path = os.path.join(output_dir, f"experiment_summary_{timestamp}.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"Experiment summary saved to {summary_path}")
    return summary

def visualize_training_progress(history_dict, save_path=None):
    """
    Visualize training progress for multiple models
    
    Args:
        history_dict (dict): Dictionary of training histories
        save_path (str): Path to save the plot
    """
    n_models = len(history_dict)
    fig, axes = plt.subplots(2, n_models, figsize=(5*n_models, 10))
    
    if n_models == 1:
        axes = axes.reshape(2, 1)
    
    for i, (model_name, history) in enumerate(history_dict.items()):
        # Plot loss
        if 'train_loss' in history and 'val_loss' in history:
            axes[0, i].plot(history['train_loss'], label='Train Loss')
            axes[0, i].plot(history['val_loss'], label='Validation Loss')
            axes[0, i].set_title(f'{model_name} - Loss')
            axes[0, i].set_xlabel('Epoch')
            axes[0, i].set_ylabel('Loss')
            axes[0, i].legend()
            axes[0, i].grid(True)
        
        # Plot accuracy
        if 'train_acc' in history and 'val_acc' in history:
            axes[1, i].plot(history['train_acc'], label='Train Accuracy')
            axes[1, i].plot(history['val_acc'], label='Validation Accuracy')
            axes[1, i].set_title(f'{model_name} - Accuracy')
            axes[1, i].set_xlabel('Epoch')
            axes[1, i].set_ylabel('Accuracy')
            axes[1, i].legend()
            axes[1, i].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def check_system_requirements():
    """
    Check if system meets requirements for the project
    
    Returns:
        dict: System information
    """
    import platform
    import psutil
    
    system_info = {
        'platform': platform.system(),
        'python_version': platform.python_version(),
        'cpu_count': psutil.cpu_count(),
        'memory_gb': psutil.virtual_memory().total / (1024**3),
        'available_memory_gb': psutil.virtual_memory().available / (1024**3),
        'cpu': f"{psutil.cpu_count()} cores",
        'ram': f"{psutil.virtual_memory().total / (1024**3):.1f} GB"
    }
    
    print("System Requirements Check:")
    print("="*40)
    print(f"Platform: {system_info['platform']}")
    print(f"Python Version: {system_info['python_version']}")
    print(f"CPU Cores: {system_info['cpu_count']}")
    print(f"Total Memory: {system_info['memory_gb']:.1f} GB")
    print(f"Available Memory: {system_info['available_memory_gb']:.1f} GB")
    
    # Check OpenCV version
    try:
        import cv2
        system_info['opencv_version'] = cv2.__version__
        print(f"OpenCV Version: {system_info['opencv_version']}")
    except ImportError:
        system_info['opencv_version'] = 'Not installed'
        print("OpenCV Version: Not installed")
    
    # Check GPU availability
    try:
        import torch
        if torch.cuda.is_available():
            system_info['gpu_available'] = True
            system_info['gpu_count'] = torch.cuda.device_count()
            system_info['gpu_name'] = torch.cuda.get_device_name(0)
            system_info['gpu'] = f"{system_info['gpu_name']} ({system_info['gpu_count']} GPU(s))"
            print(f"GPU Available: Yes")
            print(f"GPU Count: {system_info['gpu_count']}")
            print(f"GPU Name: {system_info['gpu_name']}")
        else:
            system_info['gpu_available'] = False
            system_info['gpu'] = 'Not Available'
            print("GPU Available: No")
    except ImportError:
        system_info['gpu_available'] = False
        system_info['gpu'] = 'PyTorch not installed'
        print("GPU Available: PyTorch not installed")
    
    return system_info

if __name__ == "__main__":
    # Example usage
    print("Utility functions for Pedestrian Detection Project")
    
    # Check system requirements
    system_info = check_system_requirements()
    
    print("\nUtility functions loaded successfully!")
