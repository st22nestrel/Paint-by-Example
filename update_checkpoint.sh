#!/bin/bash

# This script updates your model checkpoints to be compatible with newer PyTorch versions

if [ -z "$1" ]; then
  echo "Usage: ./update_checkpoint.sh path/to/checkpoint"
  exit 1
fi

# Activate virtual environment if it exists
if [ -d ".venv" ]; then
  source .venv/bin/activate
fi

# Run the checkpoint update script
python scripts/update_checkpoints.py --checkpoint "$1"

echo "Done! If you encounter any issues, you can restore the backup with:"
echo "./update_checkpoint.sh --restore $1"
