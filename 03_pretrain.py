"""
LayerBERT-IPS: Pretraining Script with 4 Tasks
Implements MFM, FPT, PFCC, and QRM tasks with comprehensive monitoring.
"""

import os
import sys
import yaml
import time
import json
import random
import logging
from typing import Dict, List, Tuple, Optional
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR, SequentialLR
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from tqdm import tqdm

from utils import (
    setup_logging, set_seed, get_device, save_checkpoint, load_checkpoint,
    format_time, get_memory_usage, FocalLoss
)
from model import create_model_from_config


class PretrainingDataProcessor:
    """Processes data for pretraining tasks."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.mask_prob = config['pretrain']['mask_prob']
        self.key_field_ratio = config['pretrain']['key_field_mask_ratio']
        self.vocab_size = config['model']['vocab_size']
        
        # Special tokens
        self.MASK_TOKEN = self.vocab_size - 1
        self.UNK_TOKEN = self.vocab_size - 2
        
        # Key field protocol types (IPs, MACs, ports, flags)
        self.key_field_types = [0, 1, 2, 3, 4]  # Ethernet, ARP, IPv4, TCP, UDP
    
    def create_mfm_data(self, batch: Dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Create Masked Field Model (MFM) data.
        Masks 15% of tokens, 50% from key fields, 50% random.
        """
        input_ids = batch['input_ids'].clone()
        protocol_types = batch['protocol_types']
        attention_mask = batch['attention_mask']
        
        batch_size, seq_len = input_ids.shape
        labels = input_ids.clone()
        
        # Create masking probability matrix
        mask_probs = torch.zeros_like(input_ids, dtype=torch.float)
        
        # Higher probability for key fields
        for key_type in self.key_field_types:
            key_field_mask = (protocol_types == key_type) & (attention_mask == 1)
            mask_probs[key_field_mask] = self.mask_prob * 2  # Double probability for key fields
        
        # Normal probability for other fields
        other_mask = (mask_probs == 0) & (attention_mask == 1)
        mask_probs[other_mask] = self.mask_prob
        
        # Sample masks
        mask_indices = torch.bernoulli(mask_probs).bool()
        
        # Apply masking strategy: 80% [MASK], 10% random, 10% unchanged
        rand = torch.rand_like(input_ids, dtype=torch.float)
        
        # 80% of masks -> [MASK] token
        mask_token_indices = mask_indices & (rand < 0.8)
        input_ids[mask_token_indices] = self.MASK_TOKEN
        
        # 10% of masks -> random token
        random_token_indices = mask_indices & (rand >= 0.8) & (rand < 0.9)
        random_tokens = torch.randint(0, self.vocab_size - 100, random_token_indices.sum().item())
        input_ids[random_token_indices] = random_tokens
        
        # 10% of masks -> unchanged (already done)
        
        # Only compute loss on masked tokens
        labels[~mask_indices] = -100
        
        return input_ids, labels, mask_indices
    
    def create_fpt_data(self, batch: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Create Flowlet Prediction Task (FPT) data.
        Predict relationship between two flowlets: Ordered(0), Swapped(1), Unrelated(2).
        """
        batch_size = batch['input_ids'].shape[0]
        
        # Generate random labels for now (in real scenario, use flow information)
        # 40% ordered, 30% swapped, 30% unrelated
        labels = torch.multinomial(torch.tensor([0.4, 0.3, 0.3]), batch_size, replacement=True)
        
        return labels
    
    def create_pfcc_data(self, batch: Dict) -> torch.Tensor:
        """
        Create Protocol Field Consistency Check (PFCC) data.
        Binary classification: Valid(0) vs Invalid(1) field combinations.
        """
        batch_size = batch['input_ids'].shape[0]
        protocol_types = batch['protocol_types']
        input_ids = batch['input_ids']
        
        labels = torch.zeros(batch_size, dtype=torch.long)
        
        # Simple heuristic: check for obviously invalid combinations
        # In practice, this would be more sophisticated
        for i in range(batch_size):
            # Look for invalid patterns (placeholder logic)
            has_invalid = False
            
            # Check for impossible combinations
            arp_mask = protocol_types[i] == 1  # ARP
            if arp_mask.any():
                arp_tokens = input_ids[i][arp_mask]
                # ARP operation should be 1 or 2, not > 10
                if (arp_tokens > 10).any():
                    has_invalid = True
            
            # Random corruption for training (30% invalid)
            if not has_invalid and random.random() < 0.3:
                has_invalid = True
            
            labels[i] = 1 if has_invalid else 0
        
        return labels
    
    def create_qrm_data(self, batch: Dict) -> torch.Tensor:
        """
        Create Query-Response Matching (QRM) data.
        Binary classification: Match(0) vs Mismatch(1).
        """
        batch_size = batch['input_ids'].shape[0]
        
        # Generate labels (70% match, 30% mismatch)
        labels = torch.bernoulli(torch.full((batch_size,), 0.3)).long()
        
        return labels


class PretrainingTrainer:
    """Handles pretraining with 4 tasks and comprehensive monitoring."""
    
    def __init__(self, config: Dict, model: nn.Module, train_loader: DataLoader):
        self.config = config
        self.model = model
        self.train_loader = train_loader
        self.logger = logging.getLogger(__name__)
        
        # Training parameters
        self.epochs = config['pretrain']['epochs']
        self.learning_rate = config['pretrain']['learning_rate']
        self.warmup_ratio = config['pretrain']['warmup_ratio']
        self.weight_decay = config['pretrain']['weight_decay']
        self.gradient_clip = config['pretrain']['gradient_clip']
        self.mixed_precision = config['pretrain']['mixed_precision']
        self.save_steps = config['pretrain']['save_steps']
        self.log_steps = config['pretrain']['log_steps']
        
        # Task weights
        self.mfm_weight = config['pretrain']['mfm_weight']
        self.fpt_weight = config['pretrain']['fpt_weight']
        self.pfcc_weight = config['pretrain']['pfcc_weight']
        self.qrm_weight = config['pretrain']['qrm_weight']
        
        # Setup device
        self.device = get_device(config['hardware']['gpu_id'])
        self.model.to(self.device)
        
        # Setup optimizer and scheduler
        self.setup_optimizer_scheduler()
        
        # Setup mixed precision
        self.scaler = torch.cuda.amp.GradScaler() if self.mixed_precision else None
        
        # Setup data processor
        self.data_processor = PretrainingDataProcessor(config)
        
        # Setup monitoring
        self.setup_monitoring()
        
        # Training state
        self.global_step = 0
        self.start_epoch = 0
        self.best_loss = float('inf')
        
    def setup_optimizer_scheduler(self):
        """Setup optimizer and learning rate scheduler."""
        # Optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        # Calculate scheduler parameters
        total_steps = len(self.train_loader) * self.epochs
        warmup_steps = int(total_steps * self.warmup_ratio)
        
        # Learning rate scheduler with warmup
        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_steps
        )
        
        main_scheduler = LinearLR(
            self.optimizer,
            start_factor=1.0,
            end_factor=0.1,
            total_iters=total_steps - warmup_steps
        )
        
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps]
        )
        
        self.logger.info(f"Setup scheduler: {total_steps} total steps, {warmup_steps} warmup steps")
    
    def setup_monitoring(self):
        """Setup TensorBoard and result directories."""
        self.checkpoint_dir = os.path.join(self.config['checkpoint']['save_dir'], 'pretrain')
        self.results_dir = os.path.join(self.config['visualization']['save_dir'], 'pretraining_plots')
        self.tensorboard_dir = os.path.join(self.config['logging']['tensorboard_dir'], 'pretrain')
        
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.tensorboard_dir, exist_ok=True)
        
        self.writer = SummaryWriter(self.tensorboard_dir)
        
        # Metrics tracking
        self.metrics = {
            'losses': {'total': [], 'mfm': [], 'fpt': [], 'pfcc': [], 'qrm': []},
            'accuracies': {'mfm': [], 'fpt': [], 'pfcc': [], 'qrm': []},
            'learning_rates': [],
            'step_times': []
        }
    
    def compute_losses(self, outputs: Dict, batch: Dict, processed_data: Dict) -> Dict:
        """Compute losses for all pretraining tasks."""
        losses = {}
        
        # MFM Loss (Masked Language Model)
        if 'mfm_logits' in outputs:
            mfm_logits = outputs['mfm_logits']  # [batch, seq, vocab]
            mfm_labels = processed_data['mfm_labels']  # [batch, seq]
            
            # Flatten for cross entropy
            mfm_logits_flat = mfm_logits.view(-1, mfm_logits.size(-1))
            mfm_labels_flat = mfm_labels.view(-1)
            
            losses['mfm'] = F.cross_entropy(mfm_logits_flat, mfm_labels_flat, ignore_index=-100)
        
        # FPT Loss (Flowlet Prediction Task)
        if 'fpt_logits' in outputs:
            fpt_logits = outputs['fpt_logits']  # [batch, 3]
            fpt_labels = processed_data['fpt_labels']  # [batch]
            losses['fpt'] = F.cross_entropy(fpt_logits, fpt_labels)
        
        # PFCC Loss (Protocol Field Consistency Check)
        if 'pfcc_logits' in outputs:
            pfcc_logits = outputs['pfcc_logits']  # [batch, 2]
            pfcc_labels = processed_data['pfcc_labels']  # [batch]
            losses['pfcc'] = F.cross_entropy(pfcc_logits, pfcc_labels)
        
        # QRM Loss (Query-Response Matching)
        if 'qrm_logits' in outputs:
            qrm_logits = outputs['qrm_logits']  # [batch, 2]
            qrm_labels = processed_data['qrm_labels']  # [batch]
            losses['qrm'] = F.cross_entropy(qrm_logits, qrm_labels)
        
        # Combined loss
        total_loss = (
            self.mfm_weight * losses.get('mfm', 0) +
            self.fpt_weight * losses.get('fpt', 0) +
            self.pfcc_weight * losses.get('pfcc', 0) +
            self.qrm_weight * losses.get('qrm', 0)
        )
        
        losses['total'] = total_loss
        
        return losses
    
    def compute_accuracies(self, outputs: Dict, processed_data: Dict) -> Dict:
        """Compute accuracies for all tasks."""
        accuracies = {}
        
        # MFM Accuracy
        if 'mfm_logits' in outputs:
            mfm_logits = outputs['mfm_logits']
            mfm_labels = processed_data['mfm_labels']
            mask_indices = processed_data['mfm_mask']
            
            # Only compute accuracy on masked tokens
            if mask_indices.sum() > 0:
                masked_logits = mfm_logits[mask_indices]
                masked_labels = mfm_labels[mask_indices]
                masked_labels = masked_labels[masked_labels != -100]  # Remove -100 labels
                
                if len(masked_labels) > 0:
                    predictions = masked_logits.argmax(dim=-1)
                    accuracies['mfm'] = (predictions == masked_labels).float().mean().item()
                else:
                    accuracies['mfm'] = 0.0
            else:
                accuracies['mfm'] = 0.0
        
        # FPT Accuracy
        if 'fpt_logits' in outputs:
            fpt_predictions = outputs['fpt_logits'].argmax(dim=-1)
            fpt_labels = processed_data['fpt_labels']
            accuracies['fpt'] = (fpt_predictions == fpt_labels).float().mean().item()
        
        # PFCC Accuracy
        if 'pfcc_logits' in outputs:
            pfcc_predictions = outputs['pfcc_logits'].argmax(dim=-1)
            pfcc_labels = processed_data['pfcc_labels']
            accuracies['pfcc'] = (pfcc_predictions == pfcc_labels).float().mean().item()
        
        # QRM Accuracy
        if 'qrm_logits' in outputs:
            qrm_predictions = outputs['qrm_logits'].argmax(dim=-1)
            qrm_labels = processed_data['qrm_labels']
            accuracies['qrm'] = (qrm_predictions == qrm_labels).float().mean().item()
        
        return accuracies
    
    def train_step(self, batch: Dict) -> Dict:
        """Single training step."""
        # Move batch to device
        batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        
        # Process data for pretraining tasks
        processed_data = {}
        
        # MFM data
        input_ids_masked, mfm_labels, mfm_mask = self.data_processor.create_mfm_data(batch)
        processed_data['mfm_labels'] = mfm_labels
        processed_data['mfm_mask'] = mfm_mask
        
        # Update batch with masked input
        batch['input_ids'] = input_ids_masked
        
        # Other task data
        processed_data['fpt_labels'] = self.data_processor.create_fpt_data(batch).to(self.device)
        processed_data['pfcc_labels'] = self.data_processor.create_pfcc_data(batch).to(self.device)
        processed_data['qrm_labels'] = self.data_processor.create_qrm_data(batch).to(self.device)
        
        # Forward pass
        if self.mixed_precision:
            with torch.cuda.amp.autocast():
                outputs = self.model(**batch)
                losses = self.compute_losses(outputs, batch, processed_data)
        else:
            outputs = self.model(**batch)
            losses = self.compute_losses(outputs, batch, processed_data)
        
        # Compute accuracies
        with torch.no_grad():
            accuracies = self.compute_accuracies(outputs, processed_data)
        
        # Backward pass
        if self.mixed_precision:
            self.scaler.scale(losses['total']).backward()
            
            if self.gradient_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            losses['total'].backward()
            
            if self.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
            
            self.optimizer.step()
        
        self.optimizer.zero_grad()
        self.scheduler.step()
        
        return {
            'losses': {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in losses.items()},
            'accuracies': accuracies,
            'learning_rate': self.scheduler.get_last_lr()[0]
        }
    
    def log_metrics(self, metrics: Dict):
        """Log metrics to TensorBoard and console."""
        # TensorBoard logging
        for loss_name, loss_value in metrics['losses'].items():
            self.writer.add_scalar(f'Loss/{loss_name}', loss_value, self.global_step)
        
        for acc_name, acc_value in metrics['accuracies'].items():
            self.writer.add_scalar(f'Accuracy/{acc_name}', acc_value, self.global_step)
        
        self.writer.add_scalar('Learning_Rate', metrics['learning_rate'], self.global_step)
        self.writer.add_scalar('Memory/GPU_Memory_MB', torch.cuda.memory_allocated() / 1024**2, self.global_step)
        
        # Store metrics
        for loss_name, loss_value in metrics['losses'].items():
            self.metrics['losses'][loss_name].append(loss_value)
        
        for acc_name, acc_value in metrics['accuracies'].items():
            self.metrics['accuracies'][acc_name].append(acc_value)
        
        self.metrics['learning_rates'].append(metrics['learning_rate'])
    
    def save_model_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config,
            'metrics': self.metrics,
            'best_loss': self.best_loss
        }
        
        if self.mixed_precision:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        # Save regular checkpoint
        checkpoint_path = os.path.join(self.checkpoint_dir, f'checkpoint_step_{self.global_step}.pt')
        save_checkpoint(checkpoint, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'pretrained_layerbert_final.pt')
            save_checkpoint(checkpoint, best_path)
            
            # Also save just the model weights
            torch.save(self.model.state_dict(), 
                      os.path.join(self.checkpoint_dir, 'pretrained_weights.pt'))
    
    def generate_visualizations(self):
        """Generate comprehensive visualizations."""
        self.logger.info("Generating visualizations...")
        
        try:
            # 1. Loss curves
            self._plot_loss_curves()
            
            # 2. Accuracy curves  
            self._plot_accuracy_curves()
            
            # 3. Learning rate schedule
            self._plot_learning_rate()
            
            # 4. Protocol embeddings t-SNE
            self._plot_protocol_embeddings()
            
            # 5. Task performance summary
            self._plot_task_summary()
            
        except Exception as e:
            self.logger.error(f"Failed to generate visualizations: {str(e)}")
    
    def _plot_loss_curves(self):
        """Plot training loss curves."""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Total loss
        axes[0, 0].plot(self.metrics['losses']['total'])
        axes[0, 0].set_title('Total Loss')
        axes[0, 0].set_xlabel('Step')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].grid(True)
        
        # Individual task losses
        task_losses = ['mfm', 'fpt', 'pfcc', 'qrm']
        positions = [(0, 1), (0, 2), (1, 0), (1, 1)]
        
        for i, (task, pos) in enumerate(zip(task_losses, positions)):
            if task in self.metrics['losses'] and self.metrics['losses'][task]:
                axes[pos].plot(self.metrics['losses'][task])
                axes[pos].set_title(f'{task.upper()} Loss')
                axes[pos].set_xlabel('Step')
                axes[pos].set_ylabel('Loss')
                axes[pos].grid(True)
        
        # Loss ratios
        if len(self.metrics['losses']['total']) > 0:
            ratios = []
            for task in task_losses:
                if task in self.metrics['losses'] and self.metrics['losses'][task]:
                    ratio = np.array(self.metrics['losses'][task]) / np.array(self.metrics['losses']['total'])
                    ratios.append((task.upper(), ratio))
            
            if ratios:
                axes[1, 2].set_title('Loss Ratios')
                for task_name, ratio in ratios:
                    axes[1, 2].plot(ratio, label=task_name)
                axes[1, 2].legend()
                axes[1, 2].set_xlabel('Step')
                axes[1, 2].set_ylabel('Loss Ratio')
                axes[1, 2].grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'loss_curves.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_accuracy_curves(self):
        """Plot accuracy curves."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        task_accs = ['mfm', 'fpt', 'pfcc', 'qrm']
        positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
        
        for task, pos in zip(task_accs, positions):
            if task in self.metrics['accuracies'] and self.metrics['accuracies'][task]:
                axes[pos].plot(self.metrics['accuracies'][task])
                axes[pos].set_title(f'{task.upper()} Accuracy')
                axes[pos].set_xlabel('Step')
                axes[pos].set_ylabel('Accuracy')
                axes[pos].set_ylim([0, 1])
                axes[pos].grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'accuracy_curves.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_learning_rate(self):
        """Plot learning rate schedule."""
        plt.figure(figsize=(10, 6))
        plt.plot(self.metrics['learning_rates'])
        plt.title('Learning Rate Schedule')
        plt.xlabel('Step')
        plt.ylabel('Learning Rate')
        plt.yscale('log')
        plt.grid(True)
        plt.savefig(os.path.join(self.results_dir, 'learning_rate.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_protocol_embeddings(self):
        """Plot protocol embeddings t-SNE."""
        try:
            # Get protocol embeddings
            embeddings_dict = self.model.bert.get_protocol_embeddings()
            
            # Protocol layer embeddings
            layer_embeddings = embeddings_dict['protocol_layers'].cpu().numpy()
            layer_labels = ['SPECIAL', 'L2', 'L3', 'L4', 'L7']
            
            if len(layer_embeddings) >= 2:
                tsne = TSNE(n_components=2, random_state=42, perplexity=min(5, len(layer_embeddings)-1))
                layer_tsne = tsne.fit_transform(layer_embeddings)
                
                plt.figure(figsize=(10, 8))
                colors = plt.cm.tab10(np.linspace(0, 1, len(layer_labels)))
                
                for i, (label, color) in enumerate(zip(layer_labels, colors)):
                    if i < len(layer_tsne):
                        plt.scatter(layer_tsne[i, 0], layer_tsne[i, 1], 
                                   c=[color], s=100, label=label, alpha=0.7)
                        plt.annotate(label, (layer_tsne[i, 0], layer_tsne[i, 1]), 
                                   xytext=(5, 5), textcoords='offset points')
                
                plt.title('Protocol Layer Embeddings (t-SNE)')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.savefig(os.path.join(self.results_dir, 'protocol_layer_embeddings.png'), 
                           dpi=300, bbox_inches='tight')
                plt.close()
            
        except Exception as e:
            self.logger.warning(f"Could not generate protocol embeddings plot: {str(e)}")
    
    def _plot_task_summary(self):
        """Plot task performance summary."""
        # Get final accuracies
        final_accs = {}
        for task in ['mfm', 'fpt', 'pfcc', 'qrm']:
            if task in self.metrics['accuracies'] and self.metrics['accuracies'][task]:
                final_accs[task.upper()] = self.metrics['accuracies'][task][-1]
        
        if final_accs:
            plt.figure(figsize=(10, 6))
            tasks = list(final_accs.keys())
            accuracies = list(final_accs.values())
            
            bars = plt.bar(tasks, accuracies, color=['skyblue', 'lightgreen', 'lightcoral', 'gold'])
            plt.title('Final Task Accuracies')
            plt.ylabel('Accuracy')
            plt.ylim([0, 1])
            
            # Add value labels on bars
            for bar, acc in zip(bars, accuracies):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{acc:.3f}', ha='center', va='bottom')
            
            plt.grid(True, alpha=0.3)
            plt.savefig(os.path.join(self.results_dir, 'task_summary.png'), 
                       dpi=300, bbox_inches='tight')
            plt.close()
    
    def train(self):
        """Main training loop."""
        self.logger.info(f"Starting pretraining for {self.epochs} epochs")
        self.logger.info(f"Total training steps: {len(self.train_loader) * self.epochs}")
        
        start_time = time.time()
        
        for epoch in range(self.start_epoch, self.epochs):
            self.model.train()
            epoch_start_time = time.time()
            
            # Training loop
            epoch_metrics = {'losses': {'total': []}, 'accuracies': {}}
            
            progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.epochs}")
            
            for batch_idx, batch in enumerate(progress_bar):
                step_start_time = time.time()
                
                # Training step
                step_metrics = self.train_step(batch)
                
                # Update global step
                self.global_step += 1
                
                # Accumulate metrics
                for loss_name, loss_value in step_metrics['losses'].items():
                    if loss_name not in epoch_metrics['losses']:
                        epoch_metrics['losses'][loss_name] = []
                    epoch_metrics['losses'][loss_name].append(loss_value)
                
                for acc_name, acc_value in step_metrics['accuracies'].items():
                    if acc_name not in epoch_metrics['accuracies']:
                        epoch_metrics['accuracies'][acc_name] = []
                    epoch_metrics['accuracies'][acc_name].append(acc_value)
                
                # Log metrics
                if self.global_step % self.log_steps == 0:
                    self.log_metrics(step_metrics)
                
                # Update progress bar
                step_time = time.time() - step_start_time
                self.metrics['step_times'].append(step_time)
                
                avg_loss = np.mean(epoch_metrics['losses']['total'][-10:])  # Last 10 steps
                progress_bar.set_postfix({
                    'Loss': f'{avg_loss:.4f}',
                    'LR': f'{step_metrics["learning_rate"]:.2e}',
                    'Time': f'{step_time:.2f}s'
                })
                
                # Save checkpoint
                if self.global_step % self.save_steps == 0:
                    current_loss = avg_loss
                    is_best = current_loss < self.best_loss
                    if is_best:
                        self.best_loss = current_loss
                    
                    self.save_model_checkpoint(epoch, is_best)
                    
                    # Generate visualizations periodically
                    if self.global_step % (self.save_steps * 2) == 0:
                        self.generate_visualizations()
            
            # End of epoch
            epoch_time = time.time() - epoch_start_time
            
            # Compute epoch averages
            avg_epoch_metrics = {}
            for loss_name, losses in epoch_metrics['losses'].items():
                avg_epoch_metrics[f'avg_{loss_name}_loss'] = np.mean(losses)
            
            for acc_name, accs in epoch_metrics['accuracies'].items():
                avg_epoch_metrics[f'avg_{acc_name}_acc'] = np.mean(accs)
            
            # Log epoch summary
            self.logger.info(f"Epoch {epoch+1} completed in {format_time(epoch_time)}")
            self.logger.info(f"Average total loss: {avg_epoch_metrics.get('avg_total_loss', 0):.4f}")
            self.logger.info(f"Memory usage: {get_memory_usage()}")
            
            # Save epoch checkpoint
            self.save_model_checkpoint(epoch)
        
        # Training completed
        total_time = time.time() - start_time
        self.logger.info(f"Pretraining completed in {format_time(total_time)}")
        
        # Final checkpoint and visualizations
        self.save_model_checkpoint(self.epochs - 1, is_best=True)
        self.generate_visualizations()
        
        # Close TensorBoard writer
        self.writer.close()
        
        self.logger.info(f"All results saved to {self.results_dir}")
    
    def resume_from_checkpoint(self, checkpoint_path: str):
        """Resume training from checkpoint."""
        checkpoint = load_checkpoint(checkpoint_path)
        
        if checkpoint is None:
            self.logger.warning("Could not load checkpoint, starting from scratch")
            return
        
        # Load model state
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if self.mixed_precision and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        # Load training state
        self.start_epoch = checkpoint['epoch'] + 1
        self.global_step = checkpoint['global_step']
        self.best_loss = checkpoint.get('best_loss', float('inf'))
        self.metrics = checkpoint.get('metrics', self.metrics)
        
        self.logger.info(f"Resumed training from epoch {self.start_epoch}, step {self.global_step}")


def main():
    """Main pretraining function."""
    # Setup logging
    setup_logging("pretrain.log")
    logger = logging.getLogger(__name__)
    logger.info("Starting LayerBERT-IPS pretraining")
    
    # Set random seed
    set_seed(42)
    
    # Load configuration
    try:
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        logger.error("config.yaml not found")
        return
    
    # Load pretraining dataset
    dataset_path = os.path.join(config['data']['output_dir'], 'pretrain_dataset.pt')
    
    if not os.path.exists(dataset_path):
        logger.error(f"Pretraining dataset not found: {dataset_path}")
        logger.info("Please run 01_data_pipeline.py first")
        return
    
    try:
        dataset = torch.load(dataset_path)
        logger.info(f"Loaded pretraining dataset: {len(dataset)} samples")
    except Exception as e:
        logger.error(f"Failed to load dataset: {str(e)}")
        return
    
    # Create data loader
    train_loader = DataLoader(
        dataset,
        batch_size=config['pretrain']['batch_size'],
        shuffle=True,
        num_workers=config['hardware']['num_workers'],
        pin_memory=config['hardware']['pin_memory'],
        drop_last=True
    )
    
    logger.info(f"Created data loader: {len(train_loader)} batches per epoch")
    
    # Create model
    model = create_model_from_config(config, "pretraining")
    
    # Create trainer
    trainer = PretrainingTrainer(config, model, train_loader)
    
    # Resume from checkpoint if specified
    if config['checkpoint']['resume_from_checkpoint'] and config['checkpoint']['checkpoint_path']:
        trainer.resume_from_checkpoint(config['checkpoint']['checkpoint_path'])
    
    # Start training
    try:
        trainer.train()
        logger.info("Pretraining completed successfully!")
        
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        trainer.save_model_checkpoint(trainer.start_epoch)
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        trainer.save_model_checkpoint(trainer.start_epoch)
        raise


if __name__ == "__main__":
    main()