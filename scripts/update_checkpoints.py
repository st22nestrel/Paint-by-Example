"""
This script updates model checkpoints to be compatible with newer PyTorch versions.
It uses a safe approach that backs up original checkpoints before modifying them.
"""

import os
import sys
import torch
import argparse
import shutil
from pathlib import Path

def backup_checkpoint(ckpt_path):
    """Create a backup of the original checkpoint file."""
    backup_path = ckpt_path + '.backup'
    if not os.path.exists(backup_path):
        print(f"Creating backup of original checkpoint at {backup_path}")
        shutil.copy(ckpt_path, backup_path)
    else:
        print(f"Backup already exists at {backup_path}")
    return backup_path

def update_checkpoint(ckpt_path):
    """Update checkpoint to be compatible with newer PyTorch versions."""
    # Create a backup first
    backup_path = backup_checkpoint(ckpt_path)
    
    # Load the checkpoint
    print(f"Loading checkpoint from {ckpt_path}...")
    try:
        checkpoint = torch.load(ckpt_path, map_location="cpu")
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        print(f"You can restore the original checkpoint from {backup_path}")
        sys.exit(1)
    
    # Save with compatibility mode for newer PyTorch
    print(f"Saving checkpoint with compatibility for newer PyTorch...")
    try:
        torch.save(checkpoint, ckpt_path, _use_new_zipfile_serialization=True)
        print(f"Successfully updated checkpoint at {ckpt_path}")
    except Exception as e:
        print(f"Error saving updated checkpoint: {e}")
        print(f"You can restore the original checkpoint from {backup_path}")
        sys.exit(1)
    
    return True

def main():
    parser = argparse.ArgumentParser(description='Update PyTorch checkpoints to newer format')
    parser.add_argument('--checkpoint', type=str, required=True, 
                        help='Path to the checkpoint file')
    parser.add_argument('--restore', action='store_true',
                        help='Restore from backup instead of updating')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.checkpoint):
        print(f"Checkpoint file not found: {args.checkpoint}")
        sys.exit(1)
        
    if args.restore:
        backup_path = args.checkpoint + '.backup'
        if os.path.exists(backup_path):
            print(f"Restoring from backup at {backup_path}")
            shutil.copy(backup_path, args.checkpoint)
            print("Restoration complete")
        else:
            print(f"No backup found at {backup_path}")
        sys.exit(0)
    
    update_checkpoint(args.checkpoint)

if __name__ == '__main__':
    main()
