#!/bin/bash

# Stop on error
set -e

echo "========================================================"
echo "Paint-by-Example Setup with CUDA 12.8 PyTorch Support"
echo "========================================================"

# Check for Python 3.10
if command -v python3.10 &> /dev/null; then
    PYTHON_CMD=python3.10
    echo "Using Python 3.10"
elif command -v python3.11 &> /dev/null; then
    PYTHON_CMD=python3.11
    echo "Using Python 3.11"
elif command -v python3.12 &> /dev/null; then
    PYTHON_CMD=python3.12
    echo "Using Python 3.12"
else
    echo "Python 3.10, 3.11 or 3.12 not found. Please install one of these versions."
    exit 1
fi

# Set up Python virtual environment
echo "Setting up Python virtual environment..."
$PYTHON_CMD -m venv .venv

# Activate the virtual environment
source .venv/bin/activate

# Upgrade pip, setuptools, and wheel
echo "Upgrading pip, setuptools, and wheel..."
pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA 12.8 support
echo "Installing PyTorch with CUDA 12.8 support..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Verify PyTorch installation
echo "Verifying PyTorch installation..."
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}' if torch.cuda.is_available() else 'CUDA not available'); print(f'Python version: {__import__("sys").version}')"

# Install other requirements
echo "Installing other requirements..."
export BEZIER_IGNORE_VERSION_CHECK=1
pip install -r requirements.txt

# Install the git repositories
echo "Installing GitHub repositories..."
pip install -e git+https://github.com/CompVis/taming-transformers.git@master#egg=taming-transformers
pip install -e git+https://github.com/openai/CLIP.git@main#egg=clip

# Install the current package in development mode
echo "Installing current package in development mode..."
pip install -e .

echo "========================================================"
echo "Setup complete!"
echo "To activate the virtual environment, run:"
echo "source .venv/bin/activate"
echo ""
echo "To verify PyTorch installation in detail, run:"
echo "python verify_torch.py"
echo ""
echo "To update your model checkpoints for compatibility, run:"
echo "python scripts/update_checkpoints.py --checkpoint path/to/checkpoint"
echo "========================================================"
