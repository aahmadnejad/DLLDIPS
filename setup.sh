#!/bin/bash
# LayerBERT-IPS Environment Setup Script
# Optimized for RTX 4070 training machine

set -e  # Exit on any error

echo "========================================="
echo "LayerBERT-IPS Environment Setup"
echo "RTX 4070 + 32GB RAM Optimization"
echo "========================================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if conda is installed
if ! command -v conda &> /dev/null; then
    print_error "Conda not found. Please install Anaconda or Miniconda first."
    echo "Download from: https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi

print_status "Found conda installation"

# Check for CUDA
if command -v nvidia-smi &> /dev/null; then
    print_status "NVIDIA GPU detected:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits
else
    print_warning "No NVIDIA GPU detected. Training will be very slow on CPU."
    read -p "Continue anyway? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Create conda environment
print_status "Creating conda environment 'layerbert'..."
conda create -n layerbert python=3.9 -y

# Get conda base path for activation
CONDA_BASE=$(conda info --base)
source "$CONDA_BASE/etc/profile.d/conda.sh"

# Activate environment
print_status "Activating environment..."
conda activate layerbert

# Verify activation
if [ "$CONDA_DEFAULT_ENV" != "layerbert" ]; then
    print_error "Failed to activate layerbert environment"
    exit 1
fi

print_status "Successfully activated layerbert environment"

# Install PyTorch with CUDA support
print_status "Installing PyTorch with CUDA 11.8..."
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

# Install other dependencies
print_status "Installing additional dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Install development tools
print_status "Installing development tools..."
pip install jupyterlab ipykernel
python -m ipykernel install --user --name layerbert --display-name "LayerBERT-IPS"

# Verify GPU access
print_status "Verifying GPU access..."
python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
    # Test tensor operations
    x = torch.randn(1000, 1000).cuda()
    y = torch.randn(1000, 1000).cuda()
    z = torch.mm(x, y)
    print('✓ GPU tensor operations working')
else:
    print('⚠️  No GPU acceleration available')
"

# Create directory structure
print_status "Creating directory structure..."
mkdir -p checkpoints/pretrain
mkdir -p checkpoints/finetune
mkdir -p runs/pretrain
mkdir -p runs/finetune
mkdir -p results/pretraining_plots
mkdir -p results/finetuning_plots
mkdir -p results/evaluation_plots
mkdir -p results/explainability_plots
mkdir -p results/security_plots
mkdir -p results/ablation_plots
mkdir -p processed_data
mkdir -p logs

# Set up logging directory
mkdir -p logs
touch logs/layerbert.log

# Create sample attacks.txt if it doesn't exist
if [ ! -f "attacks.txt" ]; then
    print_status "Creating sample attacks.txt file..."
    cat > attacks.txt << 'EOF'
{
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
EOF
    print_status "Sample attacks.txt created. Update with your actual attack time windows."
fi

# Test import of key modules
print_status "Testing key module imports..."
python -c "
import torch
import numpy as np
import pandas as pd
import scapy.all
import dpkt
import sklearn
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from tqdm import tqdm
print('✓ All key modules imported successfully')
"

# Check available disk space
print_status "Checking disk space..."
AVAILABLE_SPACE=$(df -h . | tail -1 | awk '{print $4}')
print_status "Available disk space: $AVAILABLE_SPACE"

# Estimate space requirements
echo ""
print_status "Estimated space requirements:"
echo "  - Processed datasets: ~50-100GB"
echo "  - Model checkpoints: ~10-20GB"
echo "  - Training logs: ~5-10GB"
echo "  - Results/plots: ~1-2GB"
echo "  - Total estimated: ~70-150GB"
echo ""

if [[ $AVAILABLE_SPACE < "100G" ]]; then
    print_warning "Available space may be insufficient for full training"
fi

# Create activation script
cat > activate_layerbert.sh << 'EOF'
#!/bin/bash
# Quick activation script for LayerBERT-IPS environment

CONDA_BASE=$(conda info --base)
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate layerbert

echo "LayerBERT-IPS environment activated!"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"

# Optionally start jupyter lab
read -p "Start JupyterLab? (y/N): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Starting JupyterLab..."
    jupyter lab --ip=0.0.0.0 --port=8888 --no-browser
fi
EOF

chmod +x activate_layerbert.sh

# Performance optimization suggestions
echo ""
echo "========================================="
echo "RTX 4070 OPTIMIZATION RECOMMENDATIONS"
echo "========================================="
echo "1. Batch size: Use 16-32 (start with 32, reduce if OOM)"
echo "2. Mixed precision: Always enabled (FP16)"
echo "3. Workers: Set to 4 (for 32GB RAM)"
echo "4. Gradient checkpointing: Enable if running out of VRAM"
echo "5. Monitor GPU usage: nvidia-smi -l 1"
echo ""

print_status "Setup completed successfully!"
echo ""
echo "Next steps:"
echo "1. Update paths in config.yaml for your dataset"
echo "2. Run: python 01_data_pipeline.py"
echo "3. Run: python 03_pretrain.py"
echo "4. Run: python 04_finetune.py"
echo ""
echo "To activate environment later:"
echo "  conda activate layerbert"
echo "  # or"
echo "  bash activate_layerbert.sh"
echo ""
echo "Monitor training:"
echo "  tensorboard --logdir=./runs --port=6006"
echo ""
print_status "Happy training! 🚀"