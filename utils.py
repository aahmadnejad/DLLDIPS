"""
LayerBERT-IPS: Utility functions for data processing and model operations.
"""

import os
import re
import glob
import logging
import time
import random
import json
from typing import List, Tuple, Dict, Optional, Any
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from sklearn.metrics import confusion_matrix, classification_report, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import dpkt
import scapy.all as scapy


# Configure logging
def setup_logging(log_file: str = "layerbert.log", level: str = "INFO"):
    """Setup logging configuration."""
    log_level = getattr(logging, level.upper())
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Setup file handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    file_handler.setLevel(log_level)
    
    # Setup console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(log_level)
    
    # Setup root logger
    logger = logging.getLogger()
    logger.setLevel(log_level)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(gpu_id: int = 0) -> torch.device:
    """Get the appropriate device for training."""
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{gpu_id}')
        logging.info(f"Using GPU: {torch.cuda.get_device_name(gpu_id)}")
        logging.info(f"GPU memory: {torch.cuda.get_device_properties(gpu_id).total_memory / 1024**3:.1f} GB")
    else:
        device = torch.device('cpu')
        logging.warning("CUDA not available, using CPU")
    
    return device


def detect_split_files(pcap_files: List[str], pattern: str = r".*_(\d+)\.pcap$") -> List[List[str]]:
    """
    Detect and group split PCAP files based on naming pattern.
    
    Args:
        pcap_files: List of PCAP file paths
        pattern: Regex pattern to detect split files
        
    Returns:
        List of file groups (each group is a list of sequential files)
    """
    logger = logging.getLogger(__name__)
    
    # Group files by base name
    base_groups = defaultdict(list)
    standalone_files = []
    
    for file_path in pcap_files:
        match = re.search(pattern, file_path)
        if match:
            # Extract base name and sequence number
            base_name = file_path[:match.start(1)-1]  # Remove _XXX part
            seq_num = int(match.group(1))
            base_groups[base_name].append((seq_num, file_path))
        else:
            standalone_files.append([file_path])
    
    # Sort groups by sequence number
    file_groups = []
    for base_name, files in base_groups.items():
        sorted_files = [f[1] for f in sorted(files, key=lambda x: x[0])]
        file_groups.append(sorted_files)
        logger.info(f"Detected split file group: {len(sorted_files)} files with base '{base_name}'")
    
    # Add standalone files
    file_groups.extend(standalone_files)
    
    logger.info(f"Total file groups: {len(file_groups)} ({len(base_groups)} split groups, {len(standalone_files)} standalone)")
    
    return file_groups


def read_pcap_with_dpkt(file_path: str) -> List[Tuple[float, bytes]]:
    """
    Read PCAP file using dpkt and return list of (timestamp, packet_bytes).
    
    Args:
        file_path: Path to PCAP file
        
    Returns:
        List of (timestamp, packet_bytes) tuples
    """
    logger = logging.getLogger(__name__)
    packets = []
    
    try:
        with open(file_path, 'rb') as f:
            pcap_reader = dpkt.pcap.Reader(f)
            for timestamp, buf in pcap_reader:
                packets.append((timestamp, buf))
                
    except Exception as e:
        logger.error(f"Failed to read PCAP file {file_path}: {str(e)}")
        return []
    
    return packets


def merge_pcap_groups(file_group: List[str]) -> List[Tuple[float, bytes]]:
    """
    Merge multiple PCAP files and sort by timestamp.
    
    Args:
        file_group: List of PCAP file paths to merge
        
    Returns:
        Merged and sorted list of (timestamp, packet_bytes)
    """
    logger = logging.getLogger(__name__)
    
    all_packets = []
    for file_path in file_group:
        packets = read_pcap_with_dpkt(file_path)
        all_packets.extend(packets)
    
    # Sort by timestamp
    all_packets.sort(key=lambda x: x[0])
    
    if len(file_group) > 1:
        logger.info(f"Merged {len(file_group)} files into {len(all_packets)} packets")
    
    return all_packets


def parse_attacks_file(attacks_file: str) -> Dict[str, Dict[str, List[str]]]:
    """
    Parse attacks.txt file to get attack time windows.
    
    Args:
        attacks_file: Path to attacks.txt file
        
    Returns:
        Dictionary with attack info
    """
    logger = logging.getLogger(__name__)
    
    try:
        with open(attacks_file, 'r') as f:
            attacks = json.load(f)
        
        logger.info(f"Loaded attack information for {len(attacks)} attack types")
        return attacks
        
    except Exception as e:
        logger.error(f"Failed to parse attacks file {attacks_file}: {str(e)}")
        return {}


def time_to_minutes(time_str: str) -> float:
    """Convert time string (HH:MM) to minutes since midnight."""
    try:
        hours, minutes = map(int, time_str.split(':'))
        return hours * 60 + minutes
    except:
        return 0.0


def label_packet_by_time(timestamp: float, attacks_info: Dict, packet_date: str) -> str:
    """
    Label packet based on timestamp and attack time windows.
    
    Args:
        timestamp: Packet timestamp
        attacks_info: Attack information dictionary
        packet_date: Date string (e.g., "Jul7", "Jul28")
        
    Returns:
        Attack label or "benign"
    """
    # Convert timestamp to time of day in minutes
    packet_time = time.strftime("%H:%M", time.localtime(timestamp))
    packet_minutes = time_to_minutes(packet_time)
    
    for attack_name, attack_data in attacks_info.items():
        if packet_date in attack_data.get("Folders", []):
            for time_window in attack_data.get("Attack", []):
                start_str, end_str = time_window.split(" - ")
                start_minutes = time_to_minutes(start_str)
                end_minutes = time_to_minutes(end_str)
                
                if start_minutes <= packet_minutes <= end_minutes:
                    return attack_name
    
    return "benign"


def extract_protocol_fields(packet_bytes: bytes) -> Dict[str, Any]:
    """
    Extract protocol fields from packet bytes using hybrid parsing.
    
    Args:
        packet_bytes: Raw packet bytes
        
    Returns:
        Dictionary with protocol fields and metadata
    """
    fields = {
        'tokens': [],
        'protocol_layers': [],
        'protocol_types': [],
        'raw_bytes': packet_bytes[:64]  # First 64 bytes as fallback
    }
    
    try:
        # Parse with Scapy
        packet = scapy.Ether(packet_bytes)
        
        # Ethernet layer
        if packet.haslayer(scapy.Ether):
            eth = packet[scapy.Ether]
            # MAC addresses: 3 tokens of 2-bytes each
            dst_mac_bytes = bytes.fromhex(eth.dst.replace(':', ''))
            src_mac_bytes = bytes.fromhex(eth.src.replace(':', ''))
            
            # Tokenize MACs
            for i in range(0, 6, 2):
                fields['tokens'].append(int.from_bytes(dst_mac_bytes[i:i+2], 'big'))
                fields['protocol_layers'].append(1)  # L2
                fields['protocol_types'].append(0)   # Ethernet
            
            for i in range(0, 6, 2):
                fields['tokens'].append(int.from_bytes(src_mac_bytes[i:i+2], 'big'))
                fields['protocol_layers'].append(1)  # L2
                fields['protocol_types'].append(0)   # Ethernet
            
            # EtherType
            fields['tokens'].append(eth.type)
            fields['protocol_layers'].append(1)  # L2
            fields['protocol_types'].append(0)   # Ethernet
        
        # ARP layer
        if packet.haslayer(scapy.ARP):
            arp = packet[scapy.ARP]
            fields['tokens'].extend([arp.op])
            fields['protocol_layers'].extend([1])  # L2
            fields['protocol_types'].extend([1])   # ARP
            
            # IP addresses (4 bytes each)
            spa_bytes = bytes([int(x) for x in arp.psrc.split('.')])
            tpa_bytes = bytes([int(x) for x in arp.pdst.split('.')])
            
            for byte_val in spa_bytes:
                fields['tokens'].append(byte_val)
                fields['protocol_layers'].append(1)  # L2
                fields['protocol_types'].append(1)   # ARP
            
            for byte_val in tpa_bytes:
                fields['tokens'].append(byte_val)
                fields['protocol_layers'].append(1)  # L2
                fields['protocol_types'].append(1)   # ARP
        
        # IP layer
        if packet.haslayer(scapy.IP):
            ip = packet[scapy.IP]
            
            # IP header fields
            fields['tokens'].extend([ip.version << 4 | ip.ihl, ip.tos, ip.len, ip.id])
            fields['protocol_layers'].extend([2, 2, 2, 2])  # L3
            fields['protocol_types'].extend([2, 2, 2, 2])   # IPv4
            
            # Source and destination IPs
            src_bytes = bytes([int(x) for x in ip.src.split('.')])
            dst_bytes = bytes([int(x) for x in ip.dst.split('.')])
            
            for byte_val in src_bytes:
                fields['tokens'].append(byte_val)
                fields['protocol_layers'].append(2)  # L3
                fields['protocol_types'].append(2)   # IPv4
            
            for byte_val in dst_bytes:
                fields['tokens'].append(byte_val)
                fields['protocol_layers'].append(2)  # L3
                fields['protocol_types'].append(2)   # IPv4
        
        # TCP layer
        if packet.haslayer(scapy.TCP):
            tcp = packet[scapy.TCP]
            fields['tokens'].extend([tcp.sport, tcp.dport, tcp.flags])
            fields['protocol_layers'].extend([3, 3, 3])  # L4
            fields['protocol_types'].extend([3, 3, 3])   # TCP
        
        # UDP layer
        if packet.haslayer(scapy.UDP):
            udp = packet[scapy.UDP]
            fields['tokens'].extend([udp.sport, udp.dport])
            fields['protocol_layers'].extend([3, 3])  # L4
            fields['protocol_types'].extend([4, 4])   # UDP
        
        # CDP parsing (manual - problematic with Scapy)
        if b'\x01\x00\x0c\xcc\xcc\xcc' in packet_bytes[:64]:  # CDP signature
            # Manual CDP parsing would go here
            # For now, add generic CDP tokens
            fields['tokens'].extend([0xCDP1, 0xCDP2])  # Placeholder
            fields['protocol_layers'].extend([1, 1])    # L2
            fields['protocol_types'].extend([5, 5])     # CDP
        
    except Exception as e:
        # Fallback to raw bytes if parsing fails
        logging.getLogger(__name__).debug(f"Scapy parsing failed, using raw bytes: {str(e)}")
        
        # Extract first 32 bytes as tokens (16 tokens of 2 bytes each)
        for i in range(0, min(32, len(packet_bytes)), 2):
            if i + 1 < len(packet_bytes):
                token = (packet_bytes[i] << 8) | packet_bytes[i + 1]
            else:
                token = packet_bytes[i] << 8
            
            fields['tokens'].append(token)
            fields['protocol_layers'].append(0)  # SPECIAL
            fields['protocol_types'].append(99)  # RAW
    
    return fields


def create_sliding_windows(packets: List[Dict], window_size: int = 10) -> List[Dict]:
    """
    Create sliding windows from packet list.
    
    Args:
        packets: List of packet dictionaries with tokens and metadata
        window_size: Number of packets per window
        
    Returns:
        List of window dictionaries
    """
    windows = []
    
    for i in range(len(packets) - window_size + 1):
        window = {
            'tokens': [],
            'protocol_layers': [],
            'protocol_types': [],
            'attention_mask': []
        }
        
        # Concatenate packets in window
        for j in range(window_size):
            packet = packets[i + j]
            window['tokens'].extend(packet['tokens'])
            window['protocol_layers'].extend(packet['protocol_layers'])
            window['protocol_types'].extend(packet['protocol_types'])
            window['attention_mask'].extend([1] * len(packet['tokens']))
        
        windows.append(window)
    
    return windows


def pad_sequences(sequences: List[List[int]], max_length: int, pad_value: int = 0) -> torch.Tensor:
    """
    Pad sequences to maximum length.
    
    Args:
        sequences: List of sequences to pad
        max_length: Maximum sequence length
        pad_value: Value to use for padding
        
    Returns:
        Padded tensor
    """
    padded = torch.full((len(sequences), max_length), pad_value, dtype=torch.long)
    
    for i, seq in enumerate(sequences):
        seq_len = min(len(seq), max_length)
        padded[i, :seq_len] = torch.tensor(seq[:seq_len], dtype=torch.long)
    
    return padded


def save_checkpoint(checkpoint_dict: Dict, path: str):
    """Save model checkpoint."""
    logger = logging.getLogger(__name__)
    
    try:
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        torch.save(checkpoint_dict, path)
        logger.info(f"Checkpoint saved to: {path}")
        
    except Exception as e:
        logger.error(f"Failed to save checkpoint: {str(e)}")


def load_checkpoint(path: str) -> Optional[Dict]:
    """Load model checkpoint."""
    logger = logging.getLogger(__name__)
    
    try:
        if not os.path.exists(path):
            logger.warning(f"Checkpoint not found: {path}")
            return None
        
        checkpoint = torch.load(path, map_location='cpu')
        logger.info(f"Checkpoint loaded from: {path}")
        return checkpoint
        
    except Exception as e:
        logger.error(f"Failed to load checkpoint: {str(e)}")
        return None


def calculate_class_weights(labels: List[int], num_classes: int) -> torch.Tensor:
    """
    Calculate class weights for imbalanced dataset.
    
    Args:
        labels: List of class labels
        num_classes: Total number of classes
        
    Returns:
        Tensor of class weights
    """
    from collections import Counter
    
    label_counts = Counter(labels)
    total_samples = len(labels)
    
    weights = torch.zeros(num_classes)
    for class_id in range(num_classes):
        count = label_counts.get(class_id, 1)  # Avoid division by zero
        weights[class_id] = total_samples / (num_classes * count)
    
    return weights


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                         class_names: List[str], save_path: str,
                         title: str = "Confusion Matrix"):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                   class_names: List[str]) -> Dict[str, float]:
    """Compute comprehensive metrics."""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, average=None)
    
    # Overall metrics
    macro_precision = np.mean(precision)
    macro_recall = np.mean(recall)
    macro_f1 = np.mean(f1)
    
    weighted_precision = np.average(precision, weights=support)
    weighted_recall = np.average(recall, weights=support)
    weighted_f1 = np.average(f1, weights=support)
    
    metrics = {
        'accuracy': accuracy,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'weighted_precision': weighted_precision,
        'weighted_recall': weighted_recall,
        'weighted_f1': weighted_f1
    }
    
    # Per-class metrics
    for i, class_name in enumerate(class_names):
        metrics[f'{class_name}_precision'] = precision[i]
        metrics[f'{class_name}_recall'] = recall[i]
        metrics[f'{class_name}_f1'] = f1[i]
        metrics[f'{class_name}_support'] = support[i]
    
    return metrics


class FocalLoss(torch.nn.Module):
    """
    Focal Loss for addressing class imbalance.
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, 
                 class_weights: Optional[torch.Tensor] = None):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.class_weights = class_weights
        
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, weight=self.class_weights, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


class LayerBERTDataset(Dataset):
    """
    Custom dataset for LayerBERT-IPS.
    """
    
    def __init__(self, windows: List[Dict], labels: List[int], 
                 max_length: int = 512, tokenizer_vocab_size: int = 70000):
        self.windows = windows
        self.labels = labels
        self.max_length = max_length
        self.vocab_size = tokenizer_vocab_size
        
    def __len__(self):
        return len(self.windows)
    
    def __getitem__(self, idx):
        window = self.windows[idx]
        label = self.labels[idx]
        
        # Pad sequences
        tokens = window['tokens'][:self.max_length]
        protocol_layers = window['protocol_layers'][:self.max_length]
        protocol_types = window['protocol_types'][:self.max_length]
        attention_mask = window['attention_mask'][:self.max_length]
        
        # Pad to max_length
        tokens += [0] * (self.max_length - len(tokens))
        protocol_layers += [0] * (self.max_length - len(protocol_layers))
        protocol_types += [0] * (self.max_length - len(protocol_types))
        attention_mask += [0] * (self.max_length - len(attention_mask))
        
        return {
            'input_ids': torch.tensor(tokens, dtype=torch.long),
            'protocol_layers': torch.tensor(protocol_layers, dtype=torch.long),
            'protocol_types': torch.tensor(protocol_types, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'labels': torch.tensor(label, dtype=torch.long)
        }


def format_time(seconds: float) -> str:
    """Format seconds into human readable time."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds//60:.0f}m {seconds%60:.0f}s"
    else:
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        return f"{hours:.0f}h {minutes:.0f}m"


def get_memory_usage() -> str:
    """Get current GPU memory usage."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        return f"GPU Memory: {allocated:.1f}GB allocated, {reserved:.1f}GB reserved"
    return "CPU mode"


# Protocol mapping dictionaries
PROTOCOL_LAYER_MAPPING = {
    'SPECIAL': 0,
    'L2': 1,
    'L3': 2, 
    'L4': 3,
    'L7': 4
}

PROTOCOL_TYPE_MAPPING = {
    'ETHERNET': 0,
    'ARP': 1,
    'IPv4': 2,
    'TCP': 3,
    'UDP': 4,
    'CDP': 5,
    'STP': 6,
    'DHCP': 7,
    'DNS': 8,
    'HTTP': 9,
    'HTTPS': 10,
    'ICMP': 11,
    'LLDP': 12,
    'VLAN': 13,
    'RAW': 99
}

ATTACK_CLASSES = [
    'benign',
    'ARP Spoof',
    'ARP Poisoning', 
    'CAM Table Flooding',
    'CDP Attack',
    'STP Attack',
    'DHCP Starvation',
    'DHCP Spoofing',
    'VLAN Attack',
    'Impersonation Attack',
    'Switch Spoofing (type 1)',
    'Switch Spoofing (type 2)',
    'Additional Attack 1',
    'Additional Attack 2'
]

# Validation functions
def validate_config(config: Dict) -> bool:
    """Validate configuration parameters."""
    logger = logging.getLogger(__name__)
    
    required_keys = [
        'data.pretrain_root',
        'data.finetune_root', 
        'model.vocab_size',
        'model.hidden_size',
        'window.size'
    ]
    
    for key in required_keys:
        keys = key.split('.')
        current = config
        
        for k in keys:
            if k not in current:
                logger.error(f"Missing required config key: {key}")
                return False
            current = current[k]
    
    # Validate paths
    if not os.path.exists(config['data']['pretrain_root']):
        logger.error(f"Pretrain data path does not exist: {config['data']['pretrain_root']}")
        return False
    
    if not os.path.exists(config['data']['finetune_root']):
        logger.error(f"Finetune data path does not exist: {config['data']['finetune_root']}")
        return False
    
    logger.info("Configuration validation passed")
    return True


if __name__ == "__main__":
    # Test utility functions
    setup_logging()
    set_seed(42)
    device = get_device()
    
    logging.info("LayerBERT-IPS utilities module loaded successfully")