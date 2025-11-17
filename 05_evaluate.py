"""
LayerBERT-IPS: Comprehensive Evaluation Script
Generate all evaluation plots and metrics for DLL attack classification.
"""

import os
import sys
import yaml
import logging
from typing import Dict, List, Tuple, Optional
import json

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, f1_score, accuracy_score,
    precision_recall_fscore_support, roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import pandas as pd
from tqdm import tqdm

from utils import (
    setup_logging, set_seed, get_device, load_checkpoint,
    plot_confusion_matrix, compute_metrics, ATTACK_CLASSES
)
from model import create_model_from_config


class ComprehensiveEvaluator:
    """Comprehensive evaluation with all metrics and visualizations."""
    
    def __init__(self, config: Dict, model: torch.nn.Module, test_loader: DataLoader):
        self.config = config
        self.model = model
        self.test_loader = test_loader
        self.logger = logging.getLogger(__name__)
        
        # Setup device
        self.device = get_device(config['hardware']['gpu_id'])
        self.model.to(self.device)
        self.model.eval()
        
        # Results directory
        self.results_dir = os.path.join(config['visualization']['save_dir'], 'evaluation_plots')
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Class names
        self.class_names = ATTACK_CLASSES
        self.num_classes = len(self.class_names)
        
        # Evaluation results
        self.predictions = None
        self.labels = None
        self.probabilities = None
        self.metrics = {}
    
    def predict(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run inference on test set."""
        self.logger.info("Running predictions on test set...")
        
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="Predicting"):
                # Move to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                labels = batch.pop('labels')
                
                # Forward pass
                outputs = self.model(**batch)
                logits = outputs['logits']
                
                # Get predictions and probabilities
                probabilities = F.softmax(logits, dim=-1)
                predictions = logits.argmax(dim=-1)
                
                # Store results
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        self.predictions = np.array(all_predictions)
        self.labels = np.array(all_labels)
        self.probabilities = np.array(all_probabilities)
        
        self.logger.info(f"Predictions completed: {len(self.predictions)} samples")
        
        return self.predictions, self.labels, self.probabilities
    
    def compute_all_metrics(self) -> Dict:
        """Compute comprehensive metrics."""
        self.logger.info("Computing all metrics...")
        
        # Basic metrics
        accuracy = accuracy_score(self.labels, self.predictions)
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            self.labels, self.predictions, average=None, zero_division=0
        )
        
        # Averaged metrics
        macro_precision = np.mean(precision)
        macro_recall = np.mean(recall)
        macro_f1 = np.mean(f1)
        
        weighted_precision = np.average(precision, weights=support)
        weighted_recall = np.average(recall, weights=support)
        weighted_f1 = np.average(f1, weights=support)
        
        # False Positive Rate (critical for IPS)
        cm = confusion_matrix(self.labels, self.predictions)
        fpr_per_class = []
        tpr_per_class = []
        
        for i in range(self.num_classes):
            if i < len(cm):
                tn = cm.sum() - (cm[i, :].sum() + cm[:, i].sum() - cm[i, i])
                fp = cm[:, i].sum() - cm[i, i]
                fn = cm[i, :].sum() - cm[i, i]
                tp = cm[i, i]
                
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
                tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
                
                fpr_per_class.append(fpr)
                tpr_per_class.append(tpr)
            else:
                fpr_per_class.append(0)
                tpr_per_class.append(0)
        
        # ROC AUC and AP scores (handle multiclass)
        try:
            roc_auc_per_class = []
            ap_per_class = []
            
            for i in range(self.num_classes):
                if i in self.labels:  # Only compute for classes that exist in test set
                    # One-vs-rest approach
                    binary_labels = (self.labels == i).astype(int)
                    binary_probs = self.probabilities[:, i] if i < self.probabilities.shape[1] else np.zeros(len(binary_labels))
                    
                    if len(np.unique(binary_labels)) > 1:  # Need both classes for ROC
                        roc_auc = roc_auc_score(binary_labels, binary_probs)
                        ap = average_precision_score(binary_labels, binary_probs)
                    else:
                        roc_auc = 0.5  # Random performance
                        ap = binary_labels.mean()  # Proportion of positive class
                    
                    roc_auc_per_class.append(roc_auc)
                    ap_per_class.append(ap)
                else:
                    roc_auc_per_class.append(0.5)
                    ap_per_class.append(0.0)
            
            macro_roc_auc = np.mean(roc_auc_per_class)
            macro_ap = np.mean(ap_per_class)
            
        except Exception as e:
            self.logger.warning(f"Could not compute ROC AUC/AP: {str(e)}")
            roc_auc_per_class = [0.5] * self.num_classes
            ap_per_class = [0.0] * self.num_classes
            macro_roc_auc = 0.5
            macro_ap = 0.0
        
        # Compile all metrics
        self.metrics = {
            # Overall metrics
            'accuracy': accuracy,
            'macro_precision': macro_precision,
            'macro_recall': macro_recall,
            'macro_f1': macro_f1,
            'weighted_precision': weighted_precision,
            'weighted_recall': weighted_recall,
            'weighted_f1': weighted_f1,
            'macro_roc_auc': macro_roc_auc,
            'macro_ap': macro_ap,
            
            # Per-class metrics
            'per_class_precision': precision.tolist(),
            'per_class_recall': recall.tolist(),
            'per_class_f1': f1.tolist(),
            'per_class_support': support.tolist(),
            'per_class_fpr': fpr_per_class,
            'per_class_tpr': tpr_per_class,
            'per_class_roc_auc': roc_auc_per_class,
            'per_class_ap': ap_per_class,
            
            # Confusion matrix
            'confusion_matrix': cm.tolist()
        }
        
        self.logger.info(f"Computed metrics - Accuracy: {accuracy:.4f}, F1: {weighted_f1:.4f}")
        
        return self.metrics
    
    def generate_all_plots(self):
        """Generate all evaluation plots."""
        self.logger.info("Generating all evaluation plots...")
        
        try:
            # 1. Overall confusion matrix
            self._plot_overall_confusion_matrix()
            
            # 2. Per-class confusion matrices
            self._plot_per_class_confusion_matrices()
            
            # 3. ROC curves
            self._plot_roc_curves()
            
            # 4. Precision-Recall curves
            self._plot_precision_recall_curves()
            
            # 5. Per-class metrics bar chart
            self._plot_per_class_metrics()
            
            # 6. Class distribution
            self._plot_class_distribution()
            
            # 7. Error analysis
            self._plot_error_analysis()
            
            # 8. Performance summary table
            self._save_metrics_summary()
            
            self.logger.info("All evaluation plots generated successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to generate plots: {str(e)}")
    
    def _plot_overall_confusion_matrix(self):
        """Plot overall confusion matrix."""
        cm = confusion_matrix(self.labels, self.predictions)
        
        plt.figure(figsize=(14, 12))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names,
                   cbar_kws={'label': 'Count'})
        
        plt.title('Overall Confusion Matrix', fontsize=16, pad=20)
        plt.xlabel('Predicted Class', fontsize=12)
        plt.ylabel('Actual Class', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        # Add percentage annotations
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if i < len(cm) and j < len(cm[0]):
                    plt.text(j + 0.5, i + 0.7, f'({cm_percent[i, j]:.1f}%)',
                           ha='center', va='center', fontsize=8, color='red')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'confusion_matrix_overall.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_per_class_confusion_matrices(self):
        """Plot per-class binary confusion matrices."""
        fig, axes = plt.subplots(4, 4, figsize=(20, 20))
        axes = axes.flatten()
        
        for i, class_name in enumerate(self.class_names):
            if i >= len(axes):
                break
                
            # Create binary labels (class vs rest)
            binary_labels = (self.labels == i).astype(int)
            binary_predictions = (self.predictions == i).astype(int)
            
            # Compute binary confusion matrix
            cm_binary = confusion_matrix(binary_labels, binary_predictions, labels=[0, 1])
            
            # Plot
            sns.heatmap(cm_binary, annot=True, fmt='d', cmap='Blues',
                       xticklabels=['Other', class_name],
                       yticklabels=['Other', class_name],
                       ax=axes[i])
            
            axes[i].set_title(f'{class_name}\nvs Rest', fontsize=10)
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        
        # Hide unused subplots
        for i in range(len(self.class_names), len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle('Per-Class Binary Confusion Matrices', fontsize=16)
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'confusion_matrices_per_class.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_roc_curves(self):
        """Plot ROC curves for all classes."""
        plt.figure(figsize=(12, 10))
        
        colors = plt.cm.tab20(np.linspace(0, 1, self.num_classes))
        
        for i, (class_name, color) in enumerate(zip(self.class_names, colors)):
            if i >= self.probabilities.shape[1]:
                continue
                
            # Create binary labels
            binary_labels = (self.labels == i).astype(int)
            
            if len(np.unique(binary_labels)) > 1:  # Need both classes
                # Compute ROC curve
                fpr, tpr, _ = roc_curve(binary_labels, self.probabilities[:, i])
                auc = self.metrics['per_class_roc_auc'][i]
                
                plt.plot(fpr, tpr, color=color, lw=2,
                        label=f'{class_name} (AUC = {auc:.3f})')
        
        # Plot random classifier line
        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves for All Classes', fontsize=14)
        plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'roc_curves.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_precision_recall_curves(self):
        """Plot Precision-Recall curves for all classes."""
        plt.figure(figsize=(12, 10))
        
        colors = plt.cm.tab20(np.linspace(0, 1, self.num_classes))
        
        for i, (class_name, color) in enumerate(zip(self.class_names, colors)):
            if i >= self.probabilities.shape[1]:
                continue
                
            # Create binary labels
            binary_labels = (self.labels == i).astype(int)
            
            if len(np.unique(binary_labels)) > 1:  # Need both classes
                # Compute PR curve
                precision, recall, _ = precision_recall_curve(binary_labels, self.probabilities[:, i])
                ap = self.metrics['per_class_ap'][i]
                
                plt.plot(recall, precision, color=color, lw=2,
                        label=f'{class_name} (AP = {ap:.3f})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curves for All Classes', fontsize=14)
        plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'precision_recall_curves.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_per_class_metrics(self):
        """Plot per-class metrics bar chart."""
        fig, ax = plt.subplots(figsize=(16, 8))
        
        x = np.arange(len(self.class_names))
        width = 0.25
        
        # Get metrics
        precision = self.metrics['per_class_precision']
        recall = self.metrics['per_class_recall']
        f1 = self.metrics['per_class_f1']
        
        # Create bars
        bars1 = ax.bar(x - width, precision, width, label='Precision', alpha=0.8)
        bars2 = ax.bar(x, recall, width, label='Recall', alpha=0.8)
        bars3 = ax.bar(x + width, f1, width, label='F1-Score', alpha=0.8)
        
        # Customize plot
        ax.set_xlabel('Attack Classes')
        ax.set_ylabel('Score')
        ax.set_title('Per-Class Metrics: Precision, Recall, and F1-Score')
        ax.set_xticks(x)
        ax.set_xticklabels(self.class_names, rotation=45, ha='right')
        ax.legend()
        ax.set_ylim([0, 1])
        ax.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'per_class_metrics.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_class_distribution(self):
        """Plot class distribution in test set."""
        unique, counts = np.unique(self.labels, return_counts=True)
        
        plt.figure(figsize=(14, 8))
        bars = plt.bar(range(len(unique)), counts, 
                      color=plt.cm.tab20(np.linspace(0, 1, len(unique))))
        
        plt.title('Class Distribution in Test Set')
        plt.xlabel('Attack Classes')
        plt.ylabel('Number of Samples')
        plt.xticks(range(len(unique)), [self.class_names[i] for i in unique], 
                   rotation=45, ha='right')
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + counts.max() * 0.01,
                    str(count), ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'class_distribution.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_error_analysis(self):
        """Plot error analysis - most confused class pairs."""
        cm = confusion_matrix(self.labels, self.predictions)
        
        # Find most confused pairs (excluding diagonal)
        confusion_pairs = []
        for i in range(len(cm)):
            for j in range(len(cm[0])):
                if i != j and i < len(self.class_names) and j < len(self.class_names):
                    confusion_pairs.append({
                        'true_class': self.class_names[i],
                        'pred_class': self.class_names[j],
                        'count': cm[i, j],
                        'rate': cm[i, j] / cm[i, :].sum() if cm[i, :].sum() > 0 else 0
                    })
        
        # Sort by count and take top 10
        top_confusions = sorted(confusion_pairs, key=lambda x: x['count'], reverse=True)[:10]
        
        if top_confusions:
            plt.figure(figsize=(12, 8))
            
            labels = [f"{c['true_class']}\n→ {c['pred_class']}" for c in top_confusions]
            counts = [c['count'] for c in top_confusions]
            rates = [c['rate'] for c in top_confusions]
            
            bars = plt.bar(range(len(labels)), counts)
            
            # Color bars by error rate
            for bar, rate in zip(bars, rates):
                bar.set_color(plt.cm.Reds(rate))
            
            plt.title('Top 10 Most Confused Class Pairs')
            plt.xlabel('True Class → Predicted Class')
            plt.ylabel('Number of Misclassifications')
            plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
            
            # Add value labels
            for bar, count, rate in zip(bars, counts, rates):
                plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + max(counts) * 0.01,
                        f'{count}\n({rate:.1%})', ha='center', va='bottom', fontsize=8)
            
            plt.tight_layout()
            plt.savefig(os.path.join(self.results_dir, 'error_analysis.png'),
                       dpi=300, bbox_inches='tight')
            plt.close()
    
    def _save_metrics_summary(self):
        """Save metrics summary as CSV and markdown."""
        # Create per-class metrics table
        per_class_data = []
        for i, class_name in enumerate(self.class_names):
            if i < len(self.metrics['per_class_precision']):
                per_class_data.append({
                    'Class': class_name,
                    'Precision': self.metrics['per_class_precision'][i],
                    'Recall': self.metrics['per_class_recall'][i],
                    'F1-Score': self.metrics['per_class_f1'][i],
                    'Support': self.metrics['per_class_support'][i],
                    'TPR': self.metrics['per_class_tpr'][i],
                    'FPR': self.metrics['per_class_fpr'][i],
                    'ROC-AUC': self.metrics['per_class_roc_auc'][i],
                    'AP': self.metrics['per_class_ap'][i]
                })
        
        # Add overall metrics
        per_class_data.append({
            'Class': 'Macro Avg',
            'Precision': self.metrics['macro_precision'],
            'Recall': self.metrics['macro_recall'],
            'F1-Score': self.metrics['macro_f1'],
            'Support': sum(self.metrics['per_class_support']),
            'TPR': np.mean(self.metrics['per_class_tpr']),
            'FPR': np.mean(self.metrics['per_class_fpr']),
            'ROC-AUC': self.metrics['macro_roc_auc'],
            'AP': self.metrics['macro_ap']
        })
        
        per_class_data.append({
            'Class': 'Weighted Avg',
            'Precision': self.metrics['weighted_precision'],
            'Recall': self.metrics['weighted_recall'],
            'F1-Score': self.metrics['weighted_f1'],
            'Support': sum(self.metrics['per_class_support']),
            'TPR': np.average(self.metrics['per_class_tpr'], 
                            weights=self.metrics['per_class_support']),
            'FPR': np.average(self.metrics['per_class_fpr'], 
                            weights=self.metrics['per_class_support']),
            'ROC-AUC': np.average(self.metrics['per_class_roc_auc'], 
                                weights=self.metrics['per_class_support']),
            'AP': np.average(self.metrics['per_class_ap'], 
                           weights=self.metrics['per_class_support'])
        })
        
        # Save as CSV
        df = pd.DataFrame(per_class_data)
        csv_path = os.path.join(self.results_dir, 'metrics_summary.csv')
        df.to_csv(csv_path, index=False, float_format='%.4f')
        
        # Save as markdown
        md_path = os.path.join(self.results_dir, 'metrics_summary.md')
        with open(md_path, 'w') as f:
            f.write("# LayerBERT-IPS Evaluation Results\n\n")
            f.write(f"**Overall Accuracy:** {self.metrics['accuracy']:.4f}\n\n")
            f.write("## Per-Class Metrics\n\n")
            f.write(df.to_markdown(index=False, floatfmt=".4f"))
            f.write("\n\n")
        
        self.logger.info(f"Metrics summary saved to {csv_path} and {md_path}")
    
    def compare_with_baselines(self, test_features: np.ndarray):
        """Compare with baseline models."""
        self.logger.info("Comparing with baseline models...")
        
        try:
            # Random Forest baseline
            rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
            
            # Use a subset for training (simulate)
            train_size = min(1000, len(test_features) // 2)
            train_features = test_features[:train_size]
            train_labels = self.labels[:train_size]
            
            rf_model.fit(train_features, train_labels)
            rf_predictions = rf_model.predict(test_features[train_size:])
            rf_labels = self.labels[train_size:]
            
            rf_f1 = f1_score(rf_labels, rf_predictions, average='weighted')
            rf_acc = accuracy_score(rf_labels, rf_predictions)
            
            # Create comparison plot
            models = ['LayerBERT-IPS', 'Random Forest']
            f1_scores = [self.metrics['weighted_f1'], rf_f1]
            accuracies = [self.metrics['accuracy'], rf_acc]
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
            
            # F1 comparison
            bars1 = ax1.bar(models, f1_scores, color=['skyblue', 'lightcoral'])
            ax1.set_title('F1-Score Comparison')
            ax1.set_ylabel('F1-Score')
            ax1.set_ylim([0, 1])
            
            for bar, score in zip(bars1, f1_scores):
                ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                        f'{score:.4f}', ha='center', va='bottom')
            
            # Accuracy comparison
            bars2 = ax2.bar(models, accuracies, color=['skyblue', 'lightcoral'])
            ax2.set_title('Accuracy Comparison')
            ax2.set_ylabel('Accuracy')
            ax2.set_ylim([0, 1])
            
            for bar, score in zip(bars2, accuracies):
                ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                        f'{score:.4f}', ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig(os.path.join(self.results_dir, 'baseline_comparison.png'),
                       dpi=300, bbox_inches='tight')
            plt.close()
            
            self.logger.info(f"Baseline comparison - RF F1: {rf_f1:.4f}, RF Acc: {rf_acc:.4f}")
            
        except Exception as e:
            self.logger.warning(f"Could not perform baseline comparison: {str(e)}")
    
    def evaluate(self) -> Dict:
        """Run complete evaluation."""
        # Get predictions
        self.predict()
        
        # Compute metrics
        metrics = self.compute_all_metrics()
        
        # Generate plots
        self.generate_all_plots()
        
        # Try baseline comparison (simplified)
        try:
            # Create dummy features from probabilities for baseline
            self.compare_with_baselines(self.probabilities)
        except:
            pass
        
        return metrics


def main():
    """Main evaluation function."""
    # Setup logging
    setup_logging("evaluate.log")
    logger = logging.getLogger(__name__)
    logger.info("Starting LayerBERT-IPS comprehensive evaluation")
    
    # Set random seed
    set_seed(42)
    
    # Load configuration
    try:
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        logger.error("config.yaml not found")
        return
    
    # Load test dataset
    data_dir = config['data']['output_dir']
    test_dataset_path = os.path.join(data_dir, 'test_dataset.pt')
    
    if not os.path.exists(test_dataset_path):
        logger.error(f"Test dataset not found: {test_dataset_path}")
        logger.info("Please run 01_data_pipeline.py first")
        return
    
    try:
        test_dataset = torch.load(test_dataset_path)
        logger.info(f"Loaded test dataset: {len(test_dataset)} samples")
    except Exception as e:
        logger.error(f"Failed to load test dataset: {str(e)}")
        return
    
    # Create test data loader
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['evaluation']['test_batch_size'],
        shuffle=False,
        num_workers=config['hardware']['num_workers'],
        pin_memory=config['hardware']['pin_memory']
    )
    
    # Load model
    model = create_model_from_config(config, "classification")
    
    # Load best model weights
    best_model_path = os.path.join(config['checkpoint']['save_dir'], 'finetune', 'best_model.pt')
    
    if not os.path.exists(best_model_path):
        logger.error(f"Best model not found: {best_model_path}")
        logger.info("Please run 04_finetune.py first")
        return
    
    try:
        checkpoint = load_checkpoint(best_model_path)
        if checkpoint and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.info("Loaded best model weights")
        else:
            logger.error("Could not load model weights from checkpoint")
            return
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        return
    
    # Create evaluator
    evaluator = ComprehensiveEvaluator(config, model, test_loader)
    
    # Run evaluation
    try:
        metrics = evaluator.evaluate()
        
        logger.info("=" * 50)
        logger.info("EVALUATION RESULTS")
        logger.info("=" * 50)
        logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"Weighted F1-Score: {metrics['weighted_f1']:.4f}")
        logger.info(f"Macro F1-Score: {metrics['macro_f1']:.4f}")
        logger.info(f"Average FPR: {np.mean(metrics['per_class_fpr']):.4f}")
        
        # Check target performance
        target_f1 = config['evaluation']['target_f1']
        if metrics['weighted_f1'] >= target_f1:
            logger.info(f"✅ TARGET ACHIEVED: F1 {metrics['weighted_f1']:.4f} >= {target_f1}")
        else:
            logger.warning(f"❌ TARGET MISSED: F1 {metrics['weighted_f1']:.4f} < {target_f1}")
        
        logger.info("=" * 50)
        logger.info(f"All evaluation results saved to: {evaluator.results_dir}")
        
        # Save complete results
        results_json_path = os.path.join(evaluator.results_dir, 'complete_results.json')
        with open(results_json_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        logger.info("Comprehensive evaluation completed successfully!")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()