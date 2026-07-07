"""
Configuration file for the project.
"""

import os
import torch

class Config:
    """Global configuration for the project."""

    # ========== Model Settings ==========
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_WORKERS = 1

    # ========== Training Settings ==========
    SEED = 678
    BATCH_SIZE = 5 # sequence(b=3)
    GRADIENT_ACCUMULATION = 1
    MAX_GRAD_NORM = 10

    # ========== Data Paths ==========
    # Data paths should be configured in config.yaml

    # ========== Model Paths ==========
    CHECKPOINT_DIR = "./checkpoints"
    LOG_DIR = "./logs"
    RESULTS_DIR = "./results"

    # ========== Default Values ==========
    LEARNING_RATE = 1e-5
    OPTIMIZER = "Adam"
    SCHEDULER = "CosineLR"
    WARM_UP = 10
    EPOCHS = 40

    # ========== Early Stopping ==========
    PATIENCE = 10
    LOSS_TOLERANCE = 0.003


config = Config()
