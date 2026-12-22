"""
Utilities for saving and loading model/optim/state checkpoints.
"""
import glob
import logging
import os
from pathlib import Path

import torch

from training.runtime import setup_default_logging

# Set up logging
setup_default_logging()
logger = logging.getLogger(__name__)
def log0(message):
    if int(os.environ.get('RANK', 0)) == 0:
        logger.info(message)

def save_checkpoint(checkpoint_dir, step, model_data, optimizer_data, meta_data, rank=0, replicated_optimizer=False):
    pending_rank = meta_data.pop('_pending_gradients_rank', None) if isinstance(meta_data, dict) else None
    if rank == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        # Save the model state parameters
        model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
        torch.save(model_data, model_path)
        logger.info(f"Saved model parameters to: {model_path}")
        # Save the metadata dict as json
        meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.pt")
        torch.save(meta_data, meta_path)
        logger.info(f"Saved metadata to: {meta_path}")
    # Legacy shards are rank-local; full replicated optimizer states are saved once.
    if optimizer_data is not None and (not replicated_optimizer or rank == 0):
        os.makedirs(checkpoint_dir, exist_ok=True)
        optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{rank:d}.pt")
        torch.save(optimizer_data, optimizer_path)
        logger.info(f"Saved optimizer state to: {optimizer_path}")
    if pending_rank and not replicated_optimizer:
        os.makedirs(checkpoint_dir, exist_ok=True)
        pending_path = os.path.join(checkpoint_dir, f'pending_{step:06d}_rank{rank:d}.pt')
        torch.save(pending_rank, pending_path)


def load_checkpoint(checkpoint_dir, step, device, load_optimizer=False, rank=0, replicated_optimizer=False):
    # Full replicas share one optimizer state; legacy checkpoints contain rank shards.
    meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.pt")
    meta_data = torch.load(meta_path, map_location=device, weights_only=False)
    expected_layout = "replicated" if replicated_optimizer else "sharded"
    if load_optimizer and meta_data.get("optimizer_layout", "sharded") != expected_layout:
        raise ValueError("Optimizer layout differs from the checkpoint; explicit conversion is required")
    optimizer_rank = 0 if replicated_optimizer else rank
    # Load the model state
    model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
    model_data = torch.load(model_path, map_location=device, weights_only=False)
    # Load the optimizer state if requested
    optimizer_data = None
    if load_optimizer:
        optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{optimizer_rank:d}.pt")
        optimizer_data = torch.load(optimizer_path, map_location="cpu" if replicated_optimizer else device, weights_only=False)
    if load_optimizer and not replicated_optimizer:
        pending_path = os.path.join(checkpoint_dir, f"pending_{step:06d}_rank{rank:d}.pt")
        if os.path.isfile(pending_path):
            meta_data["pending_gradients_rank"] = torch.load(pending_path, map_location="cpu", weights_only=False)
    return model_data, optimizer_data, meta_data


def find_last_step(checkpoint_dir: str | Path) -> int:
    checkpoint_files = glob.glob(os.path.join(str(checkpoint_dir), "model_*.pt"))
    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")

    return max(int(os.path.basename(f).split("_")[-1].split(".")[0]) for f in checkpoint_files)
