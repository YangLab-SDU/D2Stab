#!/usr/bin/env python3
"""
Unified training script for sequence and structure prediction.

Usage:
    # Train sequence model
    python scripts/train.py --task_type sequence

    # Train structure model
    python scripts/train.py --task_type structure

    # With custom config
    python scripts/train.py --task_type sequence --config config.yaml
"""

import os
import sys
import argparse
import yaml
import torch

# Add parent directory to path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from config import config
from src.common.utils import (
    set_seed,
    make_optimizer,
    make_scheduler,
)
from src.common.early_stopping import LossPCC_EarlyStopping_predsave
from src.utils.trainer import Trainer, create_dataloader


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def setup_task(task_type, config):
    """Setup task-specific configurations and models."""
    if task_type == "sequence":
        from models.seq_models import SequenceModel
        from data.seq_data import create_sequence_dataloaders
        loss_fn = "sequence"
        print("Using sequence prediction model")
    elif task_type == "structure":
        from models.struct_models import StructureModel
        from data.struct_data import create_structure_dataloaders
        loss_fn = "structure"
        print("Using structure prediction model")
    else:
        raise ValueError(f"Unknown task type: {task_type}")

    return loss_fn


def train_sequence_task(config_path):
    """Train sequence prediction model."""
    # Load config
    cfg = load_config(config_path)

    # Set seed
    set_seed(cfg.get('training', {}).get('seed', config.SEED))

    # Create directories
    os.makedirs(cfg.get('output', {}).get('checkpoint_dir', config.CHECKPOINT_DIR), exist_ok=True)

    # Setup device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Using device: {device}")

    # Create dataloaders
    from data.seq_data import create_sequence_dataloaders

    train_loader, val_loader, test_loader = create_sequence_dataloaders(cfg)
    # Create model
    from models.seq_models import SequenceModel
    model = SequenceModel(is_ss=True)
    model = model.to(device)

    # Create optimizer and scheduler
    optimizer = make_optimizer(
        model,
        lr=cfg['training']['learning_rate'],
        optimizer_name=cfg['training']['optimizer']
    )

    scheduler = make_scheduler(
        optimizer,
        lr=cfg['training']['learning_rate'],
        training_loader=train_loader,
        epochs=cfg['training']['epochs'],
        scheduler_name=cfg['training']['scheduler'],
        warm_up=cfg['training'].get('warm_up', 5)
    )

    # Create loss function
    from utils.loss import SequenceLoss
    loss_fn = SequenceLoss()

    # Create early stopping
    early_stopping = LossPCC_EarlyStopping_predsave(
        patience=cfg['training']['patience'],
        loss_tolerance=cfg['training']['loss_tolerance'],
        verbose=True,
        path=os.path.join(
            cfg['output']['checkpoint_dir'],
            "sequence_best_model.pt"
        ),
        pred_save_path=os.path.join(
            cfg['output']['results_dir'],
            "sequence_best_preds.npy"
        )
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        test_dataloader=test_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        loss_fn=loss_fn,
        early_stopping=early_stopping,
        gradient_accumulation=cfg['training'].get('gradient_accumulation', 1),
        num_epochs=cfg['training']['epochs'],
        model_save_dir=cfg['output']['checkpoint_dir'],
    )

    # Train
    trainer.train()

    # Print final results
    print("\n===== FINAL RESULTS =====")
    print(f"Best Val Loss: {early_stopping.best_loss:.4f}")
    print(f"Best Val PCC: {early_stopping.best_pcc:.4f}")
    print(f"Best Val SCC: {early_stopping.best_scc:.4f}")
    print(f"Best Test PCC: {early_stopping.best_test_pcc:.4f}")
    print(f"Best Test SCC: {early_stopping.best_test_scc:.4f}")
    print(f"Best Test RMSE: {early_stopping.best_test_rmse:.4f}")


def train_structure_task(config_path):
    """Train structure prediction model."""
    # Load config
    cfg = load_config(config_path)

    # Set seed
    set_seed(cfg.get('training', {}).get('seed', config.SEED))

    # Create directories
    os.makedirs(cfg.get('output', {}).get('checkpoint_dir', config.CHECKPOINT_DIR), exist_ok=True)

    # Setup device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Using device: {device}")

    # Create dataloaders
    from data.struct_data import create_structure_dataloaders

    train_loader, val_loader, test_loader = create_structure_dataloaders(cfg)

    # Create model
    from models.struct_models import StructureModel
    model = StructureModel()
    model = model.to(device)

    # Create optimizer and scheduler
    optimizer = make_optimizer(
        model,
        lr=cfg['training']['learning_rate'],
        optimizer_name=cfg['training']['optimizer']
    )

    scheduler = make_scheduler(
        optimizer,
        lr=cfg['training']['learning_rate'],
        training_loader=train_loader,
        epochs=cfg['training']['epochs'],
        scheduler_name=cfg['training']['scheduler'],
        warm_up=cfg['training'].get('warm_up', 10)
    )

    # Create loss function
    from utils.loss import StructureLoss
    loss_fn = StructureLoss()

    # Create early stopping
    early_stopping = LossPCC_EarlyStopping_predsave(
        patience=cfg['training']['patience'],
        loss_tolerance=cfg['training']['loss_tolerance'],
        verbose=True,
        path=os.path.join(
            cfg['output']['checkpoint_dir'],
            "structure_best_model.pt"
        ),
        pred_save_path=os.path.join(
            cfg['output']['results_dir'],
            "structure_best_preds.npy"
        )
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        test_dataloader=test_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        loss_fn=loss_fn,
        early_stopping=early_stopping,
        gradient_accumulation=cfg['training'].get('gradient_accumulation', 1),
        num_epochs=cfg['training']['epochs'],
        model_save_dir=cfg['output']['checkpoint_dir'],
    )

    # Train
    trainer.train()

    # Print final results
    print("\n===== FINAL RESULTS =====")
    print(f"Best Val Loss: {early_stopping.best_loss:.4f}")
    print(f"Best Val PCC: {early_stopping.best_pcc:.4f}")
    print(f"Best Val SCC: {early_stopping.best_scc:.4f}")
    print(f"Best Test PCC: {early_stopping.best_test_pcc:.4f}")
    print(f"Best Test SCC: {early_stopping.best_test_scc:.4f}")
    print(f"Best Test RMSE: {early_stopping.best_test_rmse:.4f}")



def main():
    parser = argparse.ArgumentParser(description='Train protein stability prediction model')
    parser.add_argument(
        '--task_type',
        type=str,
        required=True,
        choices=['sequence', 'structure'],
        help='Task type: sequence or structure prediction'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Random seed (overrides config)'
    )

    args = parser.parse_args()

    if args.seed is not None:
        set_seed(args.seed)
    else:
        set_seed()

    if args.task_type == "sequence":
        train_sequence_task(args.config)
    elif args.task_type == "structure":
        train_structure_task(args.config)


if __name__ == "__main__":
    main()
