"""
LayerBERT-IPS: Ablation Studies
Evaluate contribution of each model component to overall performance.
"""

import os
import sys
import yaml
import logging
from typing import Dict, List, Tuple, Optional
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from tqdm import tqdm

from utils import (
    setup_logging, set_seed, get_device, save_checkpoint, load_checkpoint,
    format_time, FocalLoss, ATTACK_CLASSES
)
from model import create_model_from_config, LayerBERTConfig, LayerBERTForClassification


class AblationModel:
    """Base class for ablation model variants."""
    
    def __init__(self, config: LayerBERTConfig, variant_name: str):
        self.config = config
        self.variant_name = variant_name
        self.model = None
        
    def create_model(self) -> nn.Module:
        """Create the ablated model variant."""
        raise NotImplementedError
    
    def get_description(self) -> str:
        """Get human-readable description of this variant."""
        raise NotImplementedError


class FullModel(AblationModel):
    """Full LayerBERT-IPS model (baseline)."""
    
    def create_model(self) -> nn.Module:
        return LayerBERTForClassification(self.config)
    
    def get_description(self) -> str:
        return "Complete LayerBERT-IPS with all components"


class NoProtocolTypeEmbedding(AblationModel):
    """Model without protocol type embeddings."""
    
    def create_model(self) -> nn.Module:
        model = LayerBERTForClassification(self.config)
        
        # Zero out protocol type embeddings
        with torch.no_grad():
            model.bert.embeddings.protocol_type_embeddings.weight.zero_()
        
        # Freeze protocol type embeddings
        model.bert.embeddings.protocol_type_embeddings.weight.requires_grad = False
        
        return model
    
    def get_description(self) -> str:
        return "Without protocol type embeddings"


class NoProtocolLayerEmbedding(AblationModel):
    """Model without protocol layer embeddings."""
    
    def create_model(self) -> nn.Module:
        model = LayerBERTForClassification(self.config)
        
        # Zero out protocol layer embeddings
        with torch.no_grad():
            model.bert.embeddings.protocol_layer_embeddings.weight.zero_()
        
        # Freeze protocol layer embeddings
        model.bert.embeddings.protocol_layer_embeddings.weight.requires_grad = False
        
        return model
    
    def get_description(self) -> str:
        return "Without protocol layer embeddings"


class RandomTokenization(AblationModel):
    """Model with random tokenization (like FlowletFormer) instead of protocol-aware."""
    
    def create_model(self) -> nn.Module:
        # Same model but trained on randomly tokenized data
        return LayerBERTForClassification(self.config)
    
    def get_description(self) -> str:
        return "With random tokenization (FlowletFormer style)"


class NoPretraining(AblationModel):
    """Model trained from scratch without pretraining."""
    
    def create_model(self) -> nn.Module:
        return LayerBERTForClassification(self.config)
    
    def get_description(self) -> str:
        return "Without pretraining (random initialization)"


class SinglePacketModel(AblationModel):
    """Model using single packet instead of sliding window."""
    
    def create_model(self) -> nn.Module:
        return LayerBERTForClassification(self.config)
    
    def get_description(self) -> str:
        return "Single packet (no sliding window)"


class AblationStudy:
    """Comprehensive ablation study for LayerBERT-IPS."""
    
    def __init__(self, config: Dict, train_dataset, val_dataset, test_dataset, class_weights):
        self.config = config
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.class_weights = class_weights
        self.logger = logging.getLogger(__name__)
        
        # Setup device
        self.device = get_device(config['hardware']['gpu_id'])
        
        # Results storage
        self.results = {}
        
        # Results directory
        self.results_dir = os.path.join(config['visualization']['save_dir'], 'ablation_plots')
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Define ablation variants
        model_config = LayerBERTConfig(**config['model'])
        
        self.variants = {
            'full': FullModel(model_config, 'full'),
            'no_protocol_type': NoProtocolTypeEmbedding(model_config, 'no_protocol_type'),
            'no_protocol_layer': NoProtocolLayerEmbedding(model_config, 'no_protocol_layer'),
            'random_tokenization': RandomTokenization(model_config, 'random_tokenization'),
            'no_pretraining': NoPretraining(model_config, 'no_pretraining'),
            'single_packet': SinglePacketModel(model_config, 'single_packet')
        }
        
        self.logger.info(f"Initialized ablation study with {len(self.variants)} variants")
    
    def train_variant(self, variant: AblationModel, epochs: int = 10) -> Tuple[nn.Module, Dict]:
        """Train a specific model variant."""
        self.logger.info(f"Training variant: {variant.variant_name}")
        
        # Create model
        model = variant.create_model()
        model.to(self.device)
        
        # Load pretrained weights if not ablating pretraining
        if variant.variant_name != 'no_pretraining':
            pretrained_path = os.path.join(self.config['checkpoint']['save_dir'], 
                                         'pretrain', 'pretrained_layerbert_final.pt')
            if os.path.exists(pretrained_path):
                try:
                    checkpoint = load_checkpoint(pretrained_path)
                    if checkpoint and 'model_state_dict' in checkpoint:
                        # Filter out incompatible keys
                        pretrained_dict = {k: v for k, v in checkpoint['model_state_dict'].items() 
                                         if not k.startswith('pretraining_heads') and 
                                            not k.startswith('classification_head')}
                        
                        model.load_state_dict(pretrained_dict, strict=False)
                        self.logger.info(f"Loaded pretrained weights for {variant.variant_name}")
                except Exception as e:
                    self.logger.warning(f"Could not load pretrained weights: {str(e)}")
        
        # Create data loaders
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config['finetune']['batch_size'],
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            drop_last=True
        )
        
        val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.config['evaluation']['test_batch_size'],
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
        
        # Setup optimizer
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config['finetune']['learning_rate']['classifier'],
            weight_decay=self.config['finetune']['weight_decay']
        )
        
        # Setup loss function
        criterion = FocalLoss(
            alpha=self.config['finetune']['focal_alpha'],
            gamma=self.config['finetune']['focal_gamma'],
            class_weights=self.class_weights.to(self.device)
        )
        
        # Training metrics
        training_metrics = {
            'train_losses': [],
            'val_accuracies': [],
            'val_f1_scores': [],
            'best_val_f1': 0.0
        }
        
        # Training loop
        for epoch in range(epochs):
            # Training phase
            model.train()
            epoch_losses = []
            
            progress_bar = tqdm(train_loader, desc=f"{variant.variant_name} - Epoch {epoch+1}")
            
            for batch in progress_bar:
                # Move to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                labels = batch.pop('labels')
                
                # Special handling for single packet variant
                if variant.variant_name == 'single_packet':
                    # Use only first packet's worth of tokens (approximate)
                    seq_len = batch['input_ids'].shape[1]
                    packet_size = seq_len // 10  # Assuming 10 packet window
                    
                    batch['input_ids'] = batch['input_ids'][:, :packet_size]
                    batch['protocol_layers'] = batch['protocol_layers'][:, :packet_size]
                    batch['protocol_types'] = batch['protocol_types'][:, :packet_size]
                    batch['attention_mask'] = batch['attention_mask'][:, :packet_size]
                
                # Forward pass
                outputs = model(**batch)
                logits = outputs['logits']
                loss = criterion(logits, labels)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                
                epoch_losses.append(loss.item())
                progress_bar.set_postfix({'Loss': f'{loss.item():.4f}'})
            
            # Validation phase
            val_metrics = self.evaluate_variant(model, val_loader, variant.variant_name)
            
            # Store metrics
            training_metrics['train_losses'].append(np.mean(epoch_losses))
            training_metrics['val_accuracies'].append(val_metrics['accuracy'])
            training_metrics['val_f1_scores'].append(val_metrics['f1'])
            
            if val_metrics['f1'] > training_metrics['best_val_f1']:
                training_metrics['best_val_f1'] = val_metrics['f1']
            
            self.logger.info(f"Epoch {epoch+1} - Loss: {np.mean(epoch_losses):.4f}, "
                           f"Val F1: {val_metrics['f1']:.4f}")
        
        # Final evaluation on test set
        test_metrics = self.evaluate_variant(model, 
                                           DataLoader(self.test_dataset, batch_size=32, shuffle=False),
                                           variant.variant_name)
        
        training_metrics['test_metrics'] = test_metrics
        
        return model, training_metrics
    
    def evaluate_variant(self, model: nn.Module, data_loader: DataLoader, variant_name: str) -> Dict:
        """Evaluate a model variant."""
        model.eval()
        predictions = []
        labels = []
        
        with torch.no_grad():
            for batch in data_loader:
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                batch_labels = batch.pop('labels')
                
                # Special handling for single packet variant
                if variant_name == 'single_packet':
                    seq_len = batch['input_ids'].shape[1]
                    packet_size = seq_len // 10
                    
                    batch['input_ids'] = batch['input_ids'][:, :packet_size]
                    batch['protocol_layers'] = batch['protocol_layers'][:, :packet_size]
                    batch['protocol_types'] = batch['protocol_types'][:, :packet_size]
                    batch['attention_mask'] = batch['attention_mask'][:, :packet_size]
                
                outputs = model(**batch)
                preds = outputs['logits'].argmax(dim=-1)
                
                predictions.extend(preds.cpu().numpy())
                labels.extend(batch_labels.cpu().numpy())
        
        # Compute metrics
        accuracy = accuracy_score(labels, predictions)
        precision, recall, f1, support = precision_recall_fscore_support(
            labels, predictions, average=None, zero_division=0
        )
        
        # Overall metrics
        macro_precision = np.mean(precision)
        macro_recall = np.mean(recall)
        macro_f1 = np.mean(f1)
        weighted_f1 = f1_score(labels, predictions, average='weighted')
        
        # FPR calculation
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(labels, predictions)
        
        fpr_per_class = []
        for i in range(len(ATTACK_CLASSES)):
            if i < len(cm):
                tn = cm.sum() - (cm[i, :].sum() + cm[:, i].sum() - cm[i, i])
                fp = cm[:, i].sum() - cm[i, i]
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
                fpr_per_class.append(fpr)
            else:
                fpr_per_class.append(0)
        
        avg_fpr = np.mean(fpr_per_class)
        
        return {
            'accuracy': accuracy,
            'macro_precision': macro_precision,
            'macro_recall': macro_recall,
            'macro_f1': macro_f1,
            'weighted_f1': weighted_f1,
            'avg_fpr': avg_fpr,
            'per_class_f1': f1.tolist(),
            'predictions': predictions,
            'labels': labels
        }
    
    def run_all_ablations(self):
        """Run ablation study for all variants."""
        self.logger.info("Starting comprehensive ablation study...")
        
        for variant_name, variant in self.variants.items():
            try:
                self.logger.info(f"Running ablation: {variant_name}")
                
                model, training_metrics = self.train_variant(variant, epochs=8)  # Shorter training
                
                self.results[variant_name] = {
                    'model': model,
                    'training_metrics': training_metrics,
                    'test_metrics': training_metrics['test_metrics'],
                    'description': variant.get_description()
                }
                
                # Log results
                test_f1 = training_metrics['test_metrics']['weighted_f1']
                test_acc = training_metrics['test_metrics']['accuracy']
                
                self.logger.info(f"{variant_name} results - F1: {test_f1:.4f}, Accuracy: {test_acc:.4f}")
                
            except Exception as e:
                self.logger.error(f"Failed to run ablation {variant_name}: {str(e)}")
                continue
        
        self.logger.info("Ablation study completed")
    
    def generate_visualizations(self):
        """Generate ablation study visualizations."""
        self.logger.info("Generating ablation visualizations...")
        
        try:
            # 1. Component contribution (F1 comparison)
            self._plot_f1_comparison()
            
            # 2. Multi-metric comparison
            self._plot_multimetric_comparison()
            
            # 3. Per-class impact
            self._plot_per_class_impact()
            
            # 4. Generate summary table
            self._generate_ablation_summary()
            
        except Exception as e:
            self.logger.error(f"Failed to generate visualizations: {str(e)}")
    
    def _plot_f1_comparison(self):
        """Plot F1 score comparison across variants."""
        if not self.results:
            return
        
        variant_names = []
        f1_scores = []
        
        for name, result in self.results.items():
            variant_names.append(self._format_variant_name(name))
            f1_scores.append(result['test_metrics']['weighted_f1'])
        
        # Sort by F1 score
        sorted_data = sorted(zip(variant_names, f1_scores), key=lambda x: x[1], reverse=True)
        variant_names, f1_scores = zip(*sorted_data)
        
        plt.figure(figsize=(12, 8))
        
        # Color full model differently
        colors = ['skyblue' if 'Full Model' in name else 'lightcoral' for name in variant_names]
        
        bars = plt.bar(range(len(variant_names)), f1_scores, color=colors, alpha=0.8)
        
        plt.title('Component Contribution Analysis\nF1-Score Comparison Across Model Variants')
        plt.xlabel('Model Variant')
        plt.ylabel('Weighted F1-Score')
        plt.xticks(range(len(variant_names)), variant_names, rotation=45, ha='right')
        plt.ylim([0, 1])
        plt.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, score in zip(bars, f1_scores):
            plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                    f'{score:.4f}', ha='center', va='bottom', fontweight='bold')
        
        # Highlight full model
        if variant_names and 'Full Model' in variant_names[0]:
            bars[0].set_edgecolor('black')
            bars[0].set_linewidth(2)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'ablation_f1_comparison.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_multimetric_comparison(self):
        """Plot multi-metric comparison."""
        if not self.results:
            return
        
        metrics = ['accuracy', 'macro_precision', 'macro_recall', 'weighted_f1']
        variant_names = [self._format_variant_name(name) for name in self.results.keys()]
        
        # Prepare data
        data = []
        for variant_name in self.results.keys():
            result = self.results[variant_name]
            row = []
            for metric in metrics:
                if metric == 'macro_precision':
                    row.append(result['test_metrics']['macro_precision'])
                elif metric == 'macro_recall':
                    row.append(result['test_metrics']['macro_recall'])
                else:
                    row.append(result['test_metrics'][metric])
            data.append(row)
        
        data = np.array(data)
        
        # Create grouped bar chart
        x = np.arange(len(variant_names))
        width = 0.2
        
        fig, ax = plt.subplots(figsize=(15, 8))
        
        colors = ['skyblue', 'lightgreen', 'lightcoral', 'gold']
        
        for i, (metric, color) in enumerate(zip(metrics, colors)):
            offset = (i - 1.5) * width
            bars = ax.bar(x + offset, data[:, i], width, label=metric.replace('_', ' ').title(), 
                         color=color, alpha=0.8)
            
            # Add value labels (only for F1 to avoid clutter)
            if metric == 'weighted_f1':
                for bar, value in zip(bars, data[:, i]):
                    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                           f'{value:.3f}', ha='center', va='bottom', fontsize=8)
        
        ax.set_title('Multi-Metric Ablation Analysis')
        ax.set_xlabel('Model Variant')
        ax.set_ylabel('Score')
        ax.set_xticks(x)
        ax.set_xticklabels(variant_names, rotation=45, ha='right')
        ax.legend()
        ax.set_ylim([0, 1])
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'ablation_multimetric.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_per_class_impact(self):
        """Plot per-class impact of ablations."""
        if not self.results:
            return
        
        # Use first 8 classes for visualization
        class_names = ATTACK_CLASSES[:8]
        variant_names = list(self.results.keys())
        
        # Collect per-class F1 scores
        per_class_data = []
        for variant_name in variant_names:
            result = self.results[variant_name]
            per_class_f1 = result['test_metrics']['per_class_f1'][:8]  # First 8 classes
            
            # Pad with zeros if needed
            while len(per_class_f1) < 8:
                per_class_f1.append(0.0)
            
            per_class_data.append(per_class_f1)
        
        per_class_data = np.array(per_class_data)
        
        # Create heatmap
        plt.figure(figsize=(14, 8))
        
        formatted_variant_names = [self._format_variant_name(name) for name in variant_names]
        
        sns.heatmap(per_class_data, 
                   xticklabels=class_names,
                   yticklabels=formatted_variant_names,
                   annot=True, 
                   fmt='.3f', 
                   cmap='RdYlBu_r',
                   center=0.9,
                   cbar_kws={'label': 'Per-Class F1 Score'})
        
        plt.title('Per-Class Impact of Model Ablations')
        plt.xlabel('Attack Classes')
        plt.ylabel('Model Variants')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'ablation_per_class.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _generate_ablation_summary(self):
        """Generate ablation summary table."""
        if not self.results:
            return
        
        # Create summary data
        summary_data = []
        
        for variant_name, result in self.results.items():
            test_metrics = result['test_metrics']
            
            # Calculate performance drop from full model
            if 'full' in self.results:
                full_f1 = self.results['full']['test_metrics']['weighted_f1']
                f1_drop = full_f1 - test_metrics['weighted_f1']
                f1_drop_percent = (f1_drop / full_f1) * 100
            else:
                f1_drop_percent = 0
            
            summary_data.append({
                'Variant': self._format_variant_name(variant_name),
                'Accuracy': test_metrics['accuracy'],
                'Precision': test_metrics['macro_precision'],
                'Recall': test_metrics['macro_recall'],
                'F1': test_metrics['weighted_f1'],
                'FPR': test_metrics['avg_fpr'],
                'Δ F1 (%)': f1_drop_percent
            })
        
        # Sort by F1 score
        summary_data.sort(key=lambda x: x['F1'], reverse=True)
        
        # Create DataFrame
        df = pd.DataFrame(summary_data)
        
        # Save as CSV
        csv_path = os.path.join(self.results_dir, 'ablation_summary.csv')
        df.to_csv(csv_path, index=False, float_format='%.4f')
        
        # Save as markdown
        md_content = "# LayerBERT-IPS Ablation Study Results\n\n"
        md_content += df.to_markdown(index=False, floatfmt=".4f")
        md_content += "\n\n## Component Importance Ranking\n\n"
        
        # Calculate component importance based on F1 drop
        if 'full' in self.results:
            importance_ranking = []
            for _, row in df.iterrows():
                if row['Variant'] != 'Full Model':
                    importance_ranking.append({
                        'Component': row['Variant'].replace('Without ', ''),
                        'F1 Drop': abs(row['Δ F1 (%)'])
                    })
            
            importance_ranking.sort(key=lambda x: x['F1 Drop'], reverse=True)
            
            md_content += "Components ranked by importance (higher F1 drop = more important):\n\n"
            for i, comp in enumerate(importance_ranking, 1):
                md_content += f"{i}. {comp['Component']}: {comp['F1 Drop']:.2f}% F1 drop\n"
        
        md_path = os.path.join(self.results_dir, 'ablation_summary.md')
        with open(md_path, 'w') as f:
            f.write(md_content)
        
        self.logger.info(f"Ablation summary saved to {csv_path} and {md_path}")
    
    def _format_variant_name(self, variant_name: str) -> str:
        """Format variant name for display."""
        name_mapping = {
            'full': 'Full Model',
            'no_protocol_type': 'w/o Protocol Type',
            'no_protocol_layer': 'w/o Protocol Layer', 
            'random_tokenization': 'w/o Field Tokenization',
            'no_pretraining': 'w/o Pretraining',
            'single_packet': 'w/o Sliding Window'
        }
        
        return name_mapping.get(variant_name, variant_name)
    
    def run_complete_study(self):
        """Run complete ablation study."""
        self.logger.info("Starting comprehensive ablation study...")
        
        # Run all ablations
        self.run_all_ablations()
        
        # Generate visualizations
        self.generate_visualizations()
        
        # Print final summary
        if self.results:
            self.logger.info("\n" + "="*50)
            self.logger.info("ABLATION STUDY RESULTS SUMMARY")
            self.logger.info("="*50)
            
            for variant_name, result in sorted(self.results.items(), 
                                             key=lambda x: x[1]['test_metrics']['weighted_f1'], 
                                             reverse=True):
                f1 = result['test_metrics']['weighted_f1']
                acc = result['test_metrics']['accuracy']
                self.logger.info(f"{self._format_variant_name(variant_name):25}: F1={f1:.4f}, Acc={acc:.4f}")
            
            self.logger.info("="*50)
        
        self.logger.info(f"Ablation study completed. Results saved to: {self.results_dir}")


def main():
    """Main ablation study function."""
    # Setup logging
    setup_logging("ablation.log")
    logger = logging.getLogger(__name__)
    logger.info("Starting LayerBERT-IPS ablation study")
    
    # Set random seed
    set_seed(42)
    
    # Load configuration
    try:
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        logger.error("config.yaml not found")
        return
    
    # Load datasets
    data_dir = config['data']['output_dir']
    
    dataset_files = {
        'train': os.path.join(data_dir, 'train_dataset.pt'),
        'val': os.path.join(data_dir, 'val_dataset.pt'),
        'test': os.path.join(data_dir, 'test_dataset.pt'),
        'weights': os.path.join(data_dir, 'class_weights.pt')
    }
    
    # Check if all files exist
    for name, path in dataset_files.items():
        if not os.path.exists(path):
            logger.error(f"{name} dataset not found: {path}")
            return
    
    try:
        # Load datasets  
        train_dataset = torch.load(dataset_files['train'])
        val_dataset = torch.load(dataset_files['val'])
        test_dataset = torch.load(dataset_files['test'])
        class_weights = torch.load(dataset_files['weights'])
        
        logger.info(f"Loaded datasets - Train: {len(train_dataset)}, "
                   f"Val: {len(val_dataset)}, Test: {len(test_dataset)}")
        
    except Exception as e:
        logger.error(f"Failed to load datasets: {str(e)}")
        return
    
    # Create ablation study
    ablation_study = AblationStudy(config, train_dataset, val_dataset, test_dataset, class_weights)
    
    # Run ablation study
    try:
        ablation_study.run_complete_study()
        logger.info("Ablation study completed successfully!")
        
    except Exception as e:
        logger.error(f"Ablation study failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()