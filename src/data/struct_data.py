"""
Data loaders for structure prediction tasks.
"""

from torch.utils.data import DataLoader
from common.utils import (
    LMDBBIGDataset,
    collate_mutation_features_struct
)


def create_structure_dataloaders(config, is_test=False):
    """
    Create dataloaders for structure prediction tasks.

    Args:
        config: dict, configuration dictionary

    Returns:
        train_loader, val_loader, test_loader
    """
    
    test_path = config['data']['test_path']
    if is_test:
        test_dataset = LMDBBIGDataset(test_path)
        test_loader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=collate_mutation_features_struct, 
        )
        return None, None, test_loader
    train_path = config['data']['train_path']
    val_path = config['data']['valid_path']
    batch_size = config['training']['batch_size']
    num_workers = config['model']['num_workers']

    # Use appropriate dataset class based on path
    if is_test:
        test_dataset = LMDBBIGDataset(test_path)
        test_loader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=1,
            pin_memory=True
        )
        return None, None, test_loader

    train_dataset = LMDBBIGDataset(train_path)
    val_dataset = LMDBBIGDataset(val_path)

    # Test dataset
    test_dataset = LMDBBIGDataset(test_path)

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_mutation_features_struct,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        collate_fn=collate_mutation_features_struct,
        shuffle=False,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=1,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader

