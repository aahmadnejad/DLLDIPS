"""
LayerBERT-IPS: Data Pipeline for PCAP Processing and Dataset Generation
Handles split PCAP files, protocol-aware tokenization, and sliding windows.
"""

import os
import sys
import yaml
import glob
import json
import time
import logging
from typing import List, Dict, Tuple, Any, Optional
from collections import defaultdict
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import dpkt
import scapy.all as scapy

from utils import (
    setup_logging, set_seed, detect_split_files, merge_pcap_groups,
    parse_attacks_file, label_packet_by_time, extract_protocol_fields,
    create_sliding_windows, LayerBERTDataset, calculate_class_weights,
    ATTACK_CLASSES, validate_config
)


class PCAPProcessor:
    """
    Processes PCAP files with split file handling and protocol-aware tokenization.
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Configuration parameters
        self.pretrain_root = config['data']['pretrain_root']
        self.finetune_root = config['data']['finetune_root']
        self.attacks_file = config['data'].get('attacks_file', 'attacks.txt')
        self.output_dir = config['data']['output_dir']
        self.merge_split_pcaps = config['data'].get('merge_split_pcaps', True)
        self.split_file_pattern = config['data'].get('split_file_pattern', r".*_(\d+)\.pcap$")
        self.max_packet_bytes = config['processing']['max_packet_bytes']
        self.window_size = config['window']['size']
        
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Load attack information
        self.attacks_info = {}
        if os.path.exists(self.attacks_file):
            self.attacks_info = parse_attacks_file(self.attacks_file)
        else:
            self.logger.warning(f"Attacks file not found: {self.attacks_file}")
    
    def process_pretraining_data(self) -> List[Dict]:
        """
        Process pretraining data (unlabeled mixed traffic).
        Handles split PCAP files automatically.
        
        Returns:
            List of processed windows
        """
        self.logger.info("Processing pretraining data...")
        
        if not os.path.exists(self.pretrain_root):
            self.logger.error(f"Pretraining data directory not found: {self.pretrain_root}")
            return []
        
        # Find all PCAP files recursively
        pcap_files = []
        for root, dirs, files in os.walk(self.pretrain_root):
            for file in files:
                if file.endswith('.pcap') or file.endswith('.pcapng'):
                    pcap_files.append(os.path.join(root, file))
        
        if not pcap_files:
            self.logger.error(f"No PCAP files found in {self.pretrain_root}")
            return []
        
        self.logger.info(f"Found {len(pcap_files)} PCAP files")
        
        # Detect and group split files
        if self.merge_split_pcaps:
            file_groups = detect_split_files(pcap_files, self.split_file_pattern)
        else:
            file_groups = [[f] for f in pcap_files]
        
        # Process file groups
        all_windows = []
        total_packets = 0
        
        for group_idx, file_group in enumerate(tqdm(file_groups, desc="Processing PCAP groups")):
            try:
                # Merge and read packets
                packets_raw = merge_pcap_groups(file_group)
                
                if not packets_raw:
                    self.logger.warning(f"No packets found in group {group_idx}")
                    continue
                
                # Extract protocol fields
                packets_processed = []
                for timestamp, packet_bytes in tqdm(packets_raw, 
                                                  desc=f"Processing packets (group {group_idx})",
                                                  leave=False):
                    try:
                        fields = extract_protocol_fields(packet_bytes)
                        if fields['tokens']:  # Skip if no tokens extracted
                            packets_processed.append(fields)
                    except Exception as e:
                        self.logger.debug(f"Failed to process packet: {str(e)}")
                        continue
                
                # Create sliding windows
                if len(packets_processed) >= self.window_size:
                    windows = create_sliding_windows(packets_processed, self.window_size)
                    all_windows.extend(windows)
                    total_packets += len(packets_processed)
                
                self.logger.info(f"Group {group_idx}: {len(packets_processed)} packets, "
                               f"{len(windows) if len(packets_processed) >= self.window_size else 0} windows")
                
            except Exception as e:
                self.logger.error(f"Failed to process group {group_idx}: {str(e)}")
                continue
        
        self.logger.info(f"Pretraining data processing complete: "
                        f"{total_packets} packets, {len(all_windows)} windows")
        
        return all_windows
    
    def process_finetuning_data(self) -> Tuple[List[Dict], List[int]]:
        """
        Process fine-tuning data (labeled attack data).
        Handles time-windowed labeling and split PCAP files.
        
        Returns:
            Tuple of (windows, labels)
        """
        self.logger.info("Processing fine-tuning data...")
        
        if not os.path.exists(self.finetune_root):
            self.logger.error(f"Fine-tuning data directory not found: {self.finetune_root}")
            return [], []
        
        all_windows = []
        all_labels = []
        label_counts = defaultdict(int)
        
        # Process each folder (attack type)
        for folder_name in tqdm(os.listdir(self.finetune_root), desc="Processing attack folders"):
            folder_path = os.path.join(self.finetune_root, folder_name)
            
            if not os.path.isdir(folder_path):
                continue
            
            self.logger.info(f"Processing folder: {folder_name}")
            
            # Find PCAP files in folder
            pcap_files = glob.glob(os.path.join(folder_path, "*.pcap"))
            pcap_files.extend(glob.glob(os.path.join(folder_path, "*.pcapng")))
            
            if not pcap_files:
                self.logger.warning(f"No PCAP files found in {folder_path}")
                continue
            
            # Detect split files
            if self.merge_split_pcaps:
                file_groups = detect_split_files(pcap_files, self.split_file_pattern)
            else:
                file_groups = [[f] for f in pcap_files]
            
            # Process file groups
            for file_group in tqdm(file_groups, desc=f"Processing {folder_name}", leave=False):
                try:
                    # Merge and read packets
                    packets_raw = merge_pcap_groups(file_group)
                    
                    if not packets_raw:
                        continue
                    
                    # Extract protocol fields and label packets
                    packets_processed = []
                    for timestamp, packet_bytes in packets_raw:
                        try:
                            fields = extract_protocol_fields(packet_bytes)
                            if not fields['tokens']:
                                continue
                            
                            # Label packet based on timestamp and folder
                            label = label_packet_by_time(timestamp, self.attacks_info, folder_name)
                            fields['label'] = label
                            fields['timestamp'] = timestamp
                            packets_processed.append(fields)
                            
                        except Exception as e:
                            self.logger.debug(f"Failed to process packet: {str(e)}")
                            continue
                    
                    # Create sliding windows
                    if len(packets_processed) >= self.window_size:
                        windows = create_sliding_windows(packets_processed, self.window_size)
                        
                        for window in windows:
                            # Label window based on majority of packet labels
                            packet_labels = [p['label'] for p in packets_processed[:self.window_size]]
                            window_label = max(set(packet_labels), key=packet_labels.count)
                            
                            # Convert string label to numeric
                            try:
                                numeric_label = ATTACK_CLASSES.index(window_label)
                            except ValueError:
                                numeric_label = 0  # Default to benign
                            
                            all_windows.append(window)
                            all_labels.append(numeric_label)
                            label_counts[window_label] += 1
                
                except Exception as e:
                    self.logger.error(f"Failed to process file group in {folder_name}: {str(e)}")
                    continue
        
        # Log label distribution
        self.logger.info("Label distribution:")
        for label, count in sorted(label_counts.items()):
            self.logger.info(f"  {label}: {count} windows")
        
        self.logger.info(f"Fine-tuning data processing complete: "
                        f"{len(all_windows)} windows with labels")
        
        return all_windows, all_labels
    
    def create_datasets(self, windows: List[Dict], labels: List[int] = None) -> Dict:
        """
        Create PyTorch datasets from processed windows.
        
        Args:
            windows: List of window dictionaries
            labels: List of labels (None for pretraining)
            
        Returns:
            Dictionary with dataset information
        """
        self.logger.info("Creating PyTorch datasets...")
        
        max_length = self.config['model']['max_position_embeddings']
        vocab_size = self.config['model']['vocab_size']
        
        if labels is None:
            # Pretraining dataset (no labels)
            dataset = LayerBERTDataset(windows, [0] * len(windows), max_length, vocab_size)
            
            dataset_info = {
                'dataset': dataset,
                'size': len(dataset),
                'type': 'pretraining'
            }
            
        else:
            # Fine-tuning dataset (with labels)
            # Split into train/val/test (80/10/10)
            train_windows, temp_windows, train_labels, temp_labels = train_test_split(
                windows, labels, test_size=0.2, random_state=42, stratify=labels
            )
            
            val_windows, test_windows, val_labels, test_labels = train_test_split(
                temp_windows, temp_labels, test_size=0.5, random_state=42, stratify=temp_labels
            )
            
            # Create datasets
            train_dataset = LayerBERTDataset(train_windows, train_labels, max_length, vocab_size)
            val_dataset = LayerBERTDataset(val_windows, val_labels, max_length, vocab_size)
            test_dataset = LayerBERTDataset(test_windows, test_labels, max_length, vocab_size)
            
            # Calculate class weights
            class_weights = calculate_class_weights(train_labels, len(ATTACK_CLASSES))
            
            dataset_info = {
                'train_dataset': train_dataset,
                'val_dataset': val_dataset,
                'test_dataset': test_dataset,
                'class_weights': class_weights,
                'train_size': len(train_dataset),
                'val_size': len(val_dataset),
                'test_size': len(test_dataset),
                'num_classes': len(ATTACK_CLASSES),
                'type': 'finetuning'
            }
            
            # Log split information
            self.logger.info(f"Dataset splits - Train: {len(train_dataset)}, "
                           f"Val: {len(val_dataset)}, Test: {len(test_dataset)}")
        
        return dataset_info
    
    def save_datasets(self, dataset_info: Dict, prefix: str):
        """Save datasets to disk."""
        self.logger.info(f"Saving {prefix} datasets...")
        
        if dataset_info['type'] == 'pretraining':
            # Save pretraining dataset
            torch.save(dataset_info['dataset'], 
                      os.path.join(self.output_dir, f"{prefix}_dataset.pt"))
            
        else:
            # Save fine-tuning datasets
            torch.save(dataset_info['train_dataset'], 
                      os.path.join(self.output_dir, "train_dataset.pt"))
            torch.save(dataset_info['val_dataset'], 
                      os.path.join(self.output_dir, "val_dataset.pt"))
            torch.save(dataset_info['test_dataset'], 
                      os.path.join(self.output_dir, "test_dataset.pt"))
            torch.save(dataset_info['class_weights'], 
                      os.path.join(self.output_dir, "class_weights.pt"))
        
        # Save metadata
        metadata = {
            'type': dataset_info['type'],
            'num_classes': len(ATTACK_CLASSES),
            'class_names': ATTACK_CLASSES,
            'config': self.config,
            'creation_time': datetime.now().isoformat()
        }
        
        if dataset_info['type'] == 'finetuning':
            metadata.update({
                'train_size': dataset_info['train_size'],
                'val_size': dataset_info['val_size'], 
                'test_size': dataset_info['test_size']
            })
        else:
            metadata['size'] = dataset_info['size']
        
        with open(os.path.join(self.output_dir, f"{prefix}_metadata.json"), 'w') as f:
            json.dump(metadata, f, indent=2)
        
        self.logger.info(f"Datasets saved to {self.output_dir}")


def create_sample_attacks_file():
    """Create a sample attacks.txt file for testing."""
    sample_attacks = {
        "ARP Spoof": {
            "Attack": ["12:29 - 13:06", "13:12 - 13:43"],
            "Folders": ["Jul28-ARP"]
        },
        "ARP Poisoning": {
            "Attack": ["10:15 - 10:45", "11:30 - 12:00"],
            "Folders": ["Jul28-ARP"]
        },
        "CAM Table Flooding": {
            "Attack": ["10:59 - 11:33", "12:10 - 13:50"],
            "Folders": ["Jul30-CAMFlood"]
        },
        "CDP Attack": {
            "Attack": ["09:00 - 09:30", "14:00 - 14:30"],
            "Folders": ["Jul29-CDP"]
        },
        "STP Attack": {
            "Attack": ["08:00 - 08:45", "15:00 - 15:45"],
            "Folders": ["Jul31-STP"]
        },
        "DHCP Starvation": {
            "Attack": ["07:00 - 07:30", "16:00 - 16:30"],
            "Folders": ["Aug01-DHCP"]
        },
        "DHCP Spoofing": {
            "Attack": ["07:30 - 08:00", "16:30 - 17:00"],
            "Folders": ["Aug01-DHCP"]
        },
        "VLAN Attack": {
            "Attack": ["06:00 - 06:30", "18:00 - 18:30"],
            "Folders": ["Aug02-VLAN"]
        },
        "Impersonation Attack": {
            "Attack": ["05:00 - 05:30", "19:00 - 19:30"],
            "Folders": ["Aug03-Imperson"]
        },
        "Switch Spoofing (type 1)": {
            "Attack": ["04:00 - 04:30", "20:00 - 20:30"],
            "Folders": ["Aug04-SwitchSpoof1"]
        },
        "Switch Spoofing (type 2)": {
            "Attack": ["04:30 - 05:00", "20:30 - 21:00"],
            "Folders": ["Aug04-SwitchSpoof2"]
        },
        "Additional Attack 1": {
            "Attack": ["03:00 - 03:30", "21:00 - 21:30"],
            "Folders": ["Aug05-Additional1"]
        },
        "Additional Attack 2": {
            "Attack": ["03:30 - 04:00", "21:30 - 22:00"],
            "Folders": ["Aug05-Additional2"]
        }
    }
    
    with open("attacks.txt", "w") as f:
        json.dump(sample_attacks, f, indent=2)
    
    print("Sample attacks.txt file created")


def main():
    """Main data processing pipeline."""
    # Setup logging
    setup_logging("data_pipeline.log")
    logger = logging.getLogger(__name__)
    logger.info("Starting LayerBERT-IPS data processing pipeline")
    
    # Set random seed
    set_seed(42)
    
    # Load configuration
    try:
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        logger.error("config.yaml not found. Please create configuration file first.")
        return
    
    # Validate configuration
    if not validate_config(config):
        logger.error("Configuration validation failed")
        return
    
    # Create processor
    processor = PCAPProcessor(config)
    
    # Process data based on what's available
    try:
        # Check if pretraining data exists
        if os.path.exists(config['data']['pretrain_root']):
            logger.info("Processing pretraining data...")
            pretrain_windows = processor.process_pretraining_data()
            
            if pretrain_windows:
                # Create and save pretraining dataset
                pretrain_dataset_info = processor.create_datasets(pretrain_windows)
                processor.save_datasets(pretrain_dataset_info, "pretrain")
            else:
                logger.warning("No pretraining data processed")
        
        # Check if finetuning data exists
        if os.path.exists(config['data']['finetune_root']):
            logger.info("Processing fine-tuning data...")
            finetune_windows, finetune_labels = processor.process_finetuning_data()
            
            if finetune_windows and finetune_labels:
                # Create and save fine-tuning datasets
                finetune_dataset_info = processor.create_datasets(finetune_windows, finetune_labels)
                processor.save_datasets(finetune_dataset_info, "finetune")
            else:
                logger.warning("No fine-tuning data processed")
        
        logger.info("Data processing pipeline completed successfully")
        
        # Print summary
        if os.path.exists(processor.output_dir):
            files = os.listdir(processor.output_dir)
            logger.info(f"Generated files in {processor.output_dir}:")
            for file in sorted(files):
                file_path = os.path.join(processor.output_dir, file)
                size_mb = os.path.getsize(file_path) / (1024 * 1024)
                logger.info(f"  {file}: {size_mb:.1f} MB")
    
    except Exception as e:
        logger.error(f"Data processing failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()