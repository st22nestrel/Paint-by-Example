#!/bin/bash

# This script validates that your model can load with the new PyTorch version
# It attempts to load the model but stops before any inference

source .venv/bin/activate

echo "Testing model loading with PyTorch $(python -c 'import torch; print(torch.__version__)')..."
echo "CUDA version: $(python -c 'import torch; print(torch.version.cuda)' 2>/dev/null || echo 'Not available')"
echo ""

# Check if checkpoint path is provided
if [ -z "$1" ]; then
  echo "Usage: ./test_model_loading.sh path/to/checkpoint"
  exit 1
fi

# Check if checkpoint exists
if [ ! -f "$1" ]; then
  echo "ERROR: Checkpoint file not found at $1"
  exit 1
fi

# Create minimal test script
cat > test_loading.py << EOL
import sys
import torch
from omegaconf import OmegaConf
import argparse
from ldm.util import instantiate_from_config

def load_model_from_config(config, ckpt, verbose=False):
    print(f"Loading model from {ckpt}")
    pl_sd = torch.load(ckpt, map_location="cpu")
    if "global_step" in pl_sd:
        print(f"Global Step: {pl_sd['global_step']}")
    sd = pl_sd["state_dict"]
    model = instantiate_from_config(config.model)
    m, u = model.load_state_dict(sd, strict=False)
    if len(m) > 0 and verbose:
        print("missing keys:")
        print(m)
    if len(u) > 0 and verbose:
        print("unexpected keys:")
        print(u)
    return model

def main():
    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--config",
        type=str,
        default="configs/v1.yaml",
        help="path to config which constructs model",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        required=True,
        help="path to checkpoint of model",
    )
    parser.add_argument(
        "--verbose",
        action='store_true',
        help="print missing and unexpected keys",
    )
    
    opt = parser.parse_args()
    config = OmegaConf.load(opt.config)
    
    try:
        model = load_model_from_config(config, opt.ckpt, opt.verbose)
        print("Model loaded successfully!")
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        print(f"Moving model to {device}")
        model = model.to(device)
        print("Model moved successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
EOL

# Run the test
python test_loading.py --ckpt "$1" --verbose

# Clean up
rm test_loading.py

echo ""
echo "If the model loaded successfully, you're good to go!"
echo "If there were errors, you may need to update the checkpoint using:"
echo "./update_checkpoint.sh $1"
