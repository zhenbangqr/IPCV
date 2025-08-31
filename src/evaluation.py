"""
Comprehensive Evaluation Module
Compare performance of HOG+SVM, CNN, and YOLO for pedestrian detection
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import time
import json
import os
from datetime import datetime

class ModelEvaluator:
    """Comprehensive model evaluator for pedestrian detection"""
    
    def __init__(self):
        self.results = {}
        self.comparison_data = {}
    
    def evaluate_model(self, model_name, model, X_test, y_test, **kwargs):
        """
        Evaluate a single model
        
        Args:
            model_name (str): Name of the model
            model: Model object with predict/evaluate methods
            X_test (np.ndarray): Test images
            y_test (np.ndarray): Test labels
            **kwargs: Additional arguments for evaluation
            
        Returns:
            dict: Evaluation results
        """
        print(f"\n{'='*50}")
        print(f"Evaluating {model_name}")
        print(f"{'='*50}")
        
        start_time = time.time()
        
        # Evaluate model
        if hasattr(model, 'evaluate'):
            results = model.evaluate(X_test, y_test, **kwargs)
        else:
            # Fallback for models without evaluate method
            predictions, probabilities = model.predict(X_test, **kwargs)
            results = self._calculate_metrics(y_test, predictions, probabilities)
        
        evaluation_time = time.time() - start_time
        
        # Add metadata
        results['model_name'] = model_name
        results['evaluation_time'] = evaluation_time
        results['timestamp'] = datetime.now().isoformat()
        
        # Store results
        self.results[model_name] = results
        
        return results
    
    def _calculate_metrics(self, y_true, y_pred, probabilities=None):
        """Calculate evaluation metrics"""
        accuracy = accuracy_score(y_true, y_pred)
        
        # Classification report
        report = classification_report(y_true, y_pred, output_dict=True)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        results = {
            'accuracy': accuracy,
            'precision': report['weighted avg']['precision'],
            'recall': report['weighted avg']['recall'],
            'f1_score': report['weighted avg']['f1-score'],
            'confusion_matrix': cm,
            'classification_report': report
        }
        
        if probabilities is not None:
            results['probabilities'] = probabilities
        
        return results
    
    def compare_models(self, models_dict, X_test, y_test, **kwargs):
        """
        Compare multiple models
        
        Args:
            models_dict (dict): Dictionary of {model_name: model_object}
            X_test (np.ndarray): Test images
            y_test (np.ndarray): Test labels
            **kwargs: Additional arguments for evaluation
        """
        print(f"\n{'='*60}")
        print("COMPREHENSIVE MODEL COMPARISON")
        print(f"{'='*60}")
        
        # Evaluate all models
        for model_name, model in models_dict.items():
            self.evaluate_model(model_name, model, X_test, y_test, **kwargs)
        
        # Create comparison summary
        self._create_comparison_summary()
        
        return self.results
    
    def _create_comparison_summary(self):
        """Create summary comparison of all models"""
        summary_data = []
        
        for model_name, results in self.results.items():
            summary_data.append({
                'Model': model_name,
                'Accuracy': results['accuracy'],
                'Precision': results['precision'],
                'Recall': results['recall'],
                'F1-Score': results['f1_score'],
                'Inference Time (s)': results.get('avg_inference_time_per_image', 0),
                'Evaluation Time (s)': results['evaluation_time']
            })
        
        self.comparison_data = pd.DataFrame(summary_data)
    
    def plot_comparison(self, save_path=None):
        """Plot comparison of all models"""
        if self.comparison_data.empty:
            print("No comparison data available. Run compare_models() first.")
            return
        
        # Create comparison plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Accuracy comparison
        axes[0, 0].bar(self.comparison_data['Model'], self.comparison_data['Accuracy'])
        axes[0, 0].set_title('Accuracy Comparison')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Precision, Recall, F1-Score comparison
        x = np.arange(len(self.comparison_data))
        width = 0.25
        
        axes[0, 1].bar(x - width, self.comparison_data['Precision'], width, label='Precision')
        axes[0, 1].bar(x, self.comparison_data['Recall'], width, label='Recall')
        axes[0, 1].bar(x + width, self.comparison_data['F1-Score'], width, label='F1-Score')
        axes[0, 1].set_title('Precision, Recall, and F1-Score Comparison')
        axes[0, 1].set_ylabel('Score')
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(self.comparison_data['Model'], rotation=45)
        axes[0, 1].legend()
        
        # Inference time comparison
        axes[1, 0].bar(self.comparison_data['Model'], self.comparison_data['Inference Time (s)'])
        axes[1, 0].set_title('Inference Time Comparison')
        axes[1, 0].set_ylabel('Time (seconds)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Radar chart for overall performance
        categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        for i, model_name in enumerate(self.comparison_data['Model']):
            values = self.comparison_data.iloc[i][categories].values.tolist()
            values += values[:1]  # Complete the circle
            
            axes[1, 1].plot(angles, values, 'o-', linewidth=2, label=model_name)
            axes[1, 1].fill(angles, values, alpha=0.25)
        
        axes[1, 1].set_xticks(angles[:-1])
        axes[1, 1].set_xticklabels(categories)
        axes[1, 1].set_title('Overall Performance Radar Chart')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_confusion_matrices(self, save_path=None):
        """Plot confusion matrices for all models"""
        n_models = len(self.results)
        fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 5))
        
        if n_models == 1:
            axes = [axes]
        
        for i, (model_name, results) in enumerate(self.results.items()):
            cm = results['confusion_matrix']
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                       xticklabels=['Non-Pedestrian', 'Pedestrian'],
                       yticklabels=['Non-Pedestrian', 'Pedestrian'])
            axes[i].set_title(f'Confusion Matrix - {model_name}')
            axes[i].set_ylabel('True Label')
            axes[i].set_xlabel('Predicted Label')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def generate_report(self, output_dir="reports"):
        """Generate comprehensive evaluation report"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Create detailed report
        report = {
            'evaluation_summary': {
                'total_models': len(self.results),
                'evaluation_date': datetime.now().isoformat(),
                'models_evaluated': list(self.results.keys())
            },
            'model_comparison': self.comparison_data.to_dict('records') if not self.comparison_data.empty else {},
            'detailed_results': {}
        }
        
        # Add detailed results for each model
        for model_name, results in self.results.items():
            report['detailed_results'][model_name] = {
                'metrics': {
                    'accuracy': results['accuracy'],
                    'precision': results['precision'],
                    'recall': results['recall'],
                    'f1_score': results['f1_score']
                },
                'performance': {
                    'inference_time_per_image': results.get('avg_inference_time_per_image', 0),
                    'total_evaluation_time': results['evaluation_time']
                },
                'classification_report': results['classification_report']
            }
        
        # Save report as JSON
        report_path = os.path.join(output_dir, f"evaluation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        # Save comparison table as CSV
        if not self.comparison_data.empty:
            csv_path = os.path.join(output_dir, f"model_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
            self.comparison_data.to_csv(csv_path, index=False)
        
        # Generate markdown report
        self._generate_markdown_report(output_dir)
        
        print(f"Evaluation report saved to {output_dir}")
        return report_path
    
    def _generate_markdown_report(self, output_dir):
        """Generate markdown report"""
        md_content = f"""# Pedestrian Detection Model Evaluation Report

## Overview
- **Evaluation Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **Total Models Evaluated**: {len(self.results)}
- **Models**: {', '.join(self.results.keys())}

## Model Comparison Summary

"""
        
        if not self.comparison_data.empty:
            md_content += self.comparison_data.to_markdown(index=False)
        
        md_content += "\n\n## Detailed Results\n\n"
        
        for model_name, results in self.results.items():
            md_content += f"### {model_name}\n\n"
            md_content += f"- **Accuracy**: {results['accuracy']:.4f}\n"
            md_content += f"- **Precision**: {results['precision']:.4f}\n"
            md_content += f"- **Recall**: {results['recall']:.4f}\n"
            md_content += f"- **F1-Score**: {results['f1_score']:.4f}\n"
            md_content += f"- **Inference Time**: {results.get('avg_inference_time_per_image', 0):.4f} seconds\n\n"
        
        md_content += "## Recommendations\n\n"
        
        # Find best model for each metric
        if not self.comparison_data.empty:
            best_accuracy = self.comparison_data.loc[self.comparison_data['Accuracy'].idxmax(), 'Model']
            best_f1 = self.comparison_data.loc[self.comparison_data['F1-Score'].idxmax(), 'Model']
            fastest = self.comparison_data.loc[self.comparison_data['Inference Time (s)'].idxmin(), 'Model']
            
            md_content += f"- **Best Accuracy**: {best_accuracy}\n"
            md_content += f"- **Best F1-Score**: {best_f1}\n"
            md_content += f"- **Fastest Inference**: {fastest}\n\n"
        
        md_content += "## Conclusion\n\n"
        md_content += "This evaluation provides a comprehensive comparison of different pedestrian detection approaches.\n"
        md_content += "The choice of model depends on the specific requirements of the application.\n"
        
        # Save markdown report
        md_path = os.path.join(output_dir, f"evaluation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md")
        with open(md_path, 'w') as f:
            f.write(md_content)
    
    def print_summary(self):
        """Print evaluation summary"""
        if self.comparison_data.empty:
            print("No evaluation data available.")
            return
        
        print(f"\n{'='*60}")
        print("EVALUATION SUMMARY")
        print(f"{'='*60}")
        
        print(self.comparison_data.to_string(index=False))
        
        # Find best performers
        print(f"\n{'='*40}")
        print("BEST PERFORMERS")
        print(f"{'='*40}")
        
        best_accuracy = self.comparison_data.loc[self.comparison_data['Accuracy'].idxmax()]
        best_f1 = self.comparison_data.loc[self.comparison_data['F1-Score'].idxmax()]
        fastest = self.comparison_data.loc[self.comparison_data['Inference Time (s)'].idxmin()]
        
        print(f"Best Accuracy: {best_accuracy['Model']} ({best_accuracy['Accuracy']:.4f})")
        print(f"Best F1-Score: {best_f1['Model']} ({best_f1['F1-Score']:.4f})")
        print(f"Fastest Inference: {fastest['Model']} ({fastest['Inference Time (s)']:.4f}s)")

class PerformanceAnalyzer:
    """Performance analysis utilities"""
    
    @staticmethod
    def analyze_computational_complexity(models_dict, X_test, num_runs=10):
        """Analyze computational complexity of models"""
        complexity_data = {}
        
        for model_name, model in models_dict.items():
            times = []
            
            for _ in range(num_runs):
                start_time = time.time()
                if hasattr(model, 'predict'):
                    model.predict(X_test[:10])  # Test on subset
                elif hasattr(model, 'detect_pedestrians'):
                    for img in X_test[:10]:
                        model.detect_pedestrians(img)
                end_time = time.time()
                times.append(end_time - start_time)
            
            complexity_data[model_name] = {
                'mean_time': np.mean(times),
                'std_time': np.std(times),
                'min_time': np.min(times),
                'max_time': np.max(times)
            }
        
        return complexity_data
    
    @staticmethod
    def analyze_memory_usage(models_dict):
        """Analyze memory usage of models"""
        import psutil
        import os
        
        memory_data = {}
        
        for model_name, model in models_dict.items():
            process = psutil.Process(os.getpid())
            memory_before = process.memory_info().rss / 1024 / 1024  # MB
            
            # Load model (if applicable)
            if hasattr(model, 'load_model'):
                model.load_model(f"data/models/{model_name.lower().replace('+', '_')}_model.pkl")
            
            memory_after = process.memory_info().rss / 1024 / 1024  # MB
            memory_usage = memory_after - memory_before
            
            memory_data[model_name] = {
                'memory_usage_mb': memory_usage,
                'memory_before_mb': memory_before,
                'memory_after_mb': memory_after
            }
        
        return memory_data

if __name__ == "__main__":
    # Example usage
    from data_preprocessing import PedestrianDataPreprocessor
    from hog_svm import HOGSVMDetector
    from cnn_model import CNNDetector
    from yolo_detection import YOLOPedestrianDetector
    
    # Load data
    preprocessor = PedestrianDataPreprocessor()
    df = preprocessor.load_inria_dataset()
    dataset = preprocessor.prepare_dataset(df, target_size=(64, 128), augment=True)
    
    # Initialize models
    models = {
        'HOG + SVM': HOGSVMDetector(),
        'CNN': CNNDetector(model_type='custom'),
        'YOLO': YOLOPedestrianDetector(model_size='n')
    }
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Compare models
    results = evaluator.compare_models(models, dataset['X_test'], dataset['y_test'])
    
    # Generate plots
    evaluator.plot_comparison()
    evaluator.plot_confusion_matrices()
    
    # Generate report
    evaluator.generate_report()
    
    # Print summary
    evaluator.print_summary()
    
    print("Comprehensive evaluation completed!")
