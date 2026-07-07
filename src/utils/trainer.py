"""
Unified trainer utilities for sequence and structure prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np
import os


def create_dataloader(dataset, batch_size, shuffle=True, num_workers=4, collate_fn=None):
    """Create a DataLoader from dataset."""
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )


def train_epoch(model, dataloader, optimizer, device, loss_fn, gradient_accumulation=1):
    """Train model for one epoch."""
    model.train()
    total_loss = 0
    sample_count = 0

    progress_bar = tqdm(dataloader, desc="Training")
    for batch in progress_bar:
        batch = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
        optimizer.zero_grad()

        loss = loss_fn(batch, model)

        loss.backward()

        if gradient_accumulation == 1:
            torch.nn.utils.clip_grad_norm_(model.parameters(), norm_type=2, max_norm=10, error_if_nonfinite=True)
            optimizer.step()
        else:
            optimizer.step()

        total_loss += loss.item()
        sample_count += 1
        progress_bar.set_postfix({"loss": loss.item()})
        

    return total_loss / sample_count


def validate(model, dataloader, device, loss_fn=None, return_preds=False):
    """Validate model on validation set."""
    model.eval()
    total_loss = 0
    sample_count = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation"):
            batch = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}

            if loss_fn is not None:
                loss = loss_fn(batch, model, is_train=False)
                total_loss += loss.item()
            else:
                preds = model(batch)
                loss = None
                all_preds.append(preds)
                all_labels.append(batch.get("label", batch.get("labels", None)))
            sample_count += 1
            
            

    avg_loss = total_loss / sample_count if sample_count > 0 else 0

    if return_preds:
        all_preds = torch.cat(all_preds, dim=0)
        all_labels = torch.cat(all_labels, dim=0) if all_labels else None
        return avg_loss, all_preds, all_labels
    return avg_loss


def test_model(model, dataloader, device, return_preds=False, calc_metrics=True, g_r=1):
    """Test model on test set."""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Testing"):
            batch = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
            batch['pad_mask'] = None
            if hasattr(model, 'forward'):
                preds, *_ = model(batch)
            else:
                preds, *_ = model.forward(batch)

            all_preds.append(preds)
            all_labels.append(batch.get("label", batch.get("labels", None)))
    from common.utils import calc_dir_rev_metrics_with_preds, calc_dir_metrics_with_preds_two
    if g_r == 1:
        pcc_dir, rmse_dir, pcc_rev, rmse_rev, pcc_all, rmse_all, pred_test_dir, _, scc_dir, scc_rev = calc_dir_rev_metrics_with_preds(all_labels, all_preds)
    else:
        scc_dir, pcc_dir, rmse_dir, pred_test_dir = calc_dir_metrics_with_preds_two(all_labels, all_preds)
    from common.utils import evaluate_from_mutation_dict
    mutation_key = list(np.load('datasets/s669_pro_mutinfo.npy', allow_pickle=True).item().keys())
    y_true_d = {}
    y_pred_d = {}
    for i in range(len(all_labels)):
        y_true_d[mutation_key[i]] = all_labels[i].cpu().numpy()
        y_pred_d[mutation_key[i]] = all_preds[i].cpu().numpy()
    
    print(evaluate_from_mutation_dict(y_true_d, y_pred_d, save_csv_path=None, mode='min'))
    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0) if all_labels else None
    return pcc_dir, scc_dir, rmse_dir, y_pred_d, all_labels



class Trainer:
    """Unified trainer class for sequence and structure prediction."""

    def __init__(
        self,
        model,
        train_dataloader,
        val_dataloader=None,
        test_dataloader=None,
        optimizer=None,
        scheduler=None,
        device="cuda",
        loss_fn=None,
        early_stopping=None,
        gradient_accumulation=1,
        num_epochs=40,
        model_save_dir="./checkpoints",
    ):
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.test_dataloader = test_dataloader
        self.optimizer = optimizer or torch.optim.Adam(model.parameters(), lr=1e-5)
        self.scheduler = scheduler
        self.device = torch.device(device)
        self.loss_fn = loss_fn
        self.early_stopping = early_stopping
        self.gradient_accumulation = gradient_accumulation
        self.num_epochs = num_epochs
        self.model_save_dir = model_save_dir

        os.makedirs(model_save_dir, exist_ok=True)

    def train(self):
        """Train the model for specified epochs."""
        print(f"Training on device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        best_val_loss = float('inf')

        for epoch in range(self.num_epochs):
            print(f"\nEpoch {epoch + 1}/{self.num_epochs}")
            print("-" * 50)

            # Train
            train_loss = train_epoch(
                self.model,
                self.train_dataloader,
                self.optimizer,
                self.device,
                self.loss_fn,
                self.gradient_accumulation
            )

            print(f"Train Loss: {train_loss:.4f}")

            # # Validate
            # val_loss = 0
            if self.val_dataloader:
                val_loss = validate(
                    self.model,
                    self.val_dataloader,
                    self.device,
                    self.loss_fn
                )
                print(f"Val Loss: {val_loss:.4f}")

                # Test
                test_pcc, test_scc, test_rmse, y_pred_d, _ = test_model(
                    self.model,
                    self.test_dataloader,
                    self.device,
                    g_r=2
                )
                print(f"Test PCC: {test_pcc:.4f}, SCC: {test_scc:.4f}, RMSE: {test_rmse:.4f}")
            # Step scheduler
            if self.scheduler:
                self.scheduler.step(epoch)

            # Early stopping
            if self.early_stopping:
                self.early_stopping.update_test_metrics(test_pcc,test_scc,test_rmse, 0,0,0,0,0,0, y_pred_d, None)
                self.early_stopping(
                    val_loss,
                    test_pcc if test_pcc > -1 else 0,
                    test_scc if test_scc > -1 else 0,
                    self.model
                )

                # Save best model
                # if val_loss < best_val_loss:
                #     best_val_loss = val_loss
                #     checkpoint_path = os.path.join(
                #         self.model_save_dir,
                #         "best_model.pt"
                #     )
                #     torch.save(self.model.state_dict(), checkpoint_path)
                #     print(f"Saved best model to {checkpoint_path}")
                if self.early_stopping.early_stop:
                    print("\nEarly stopping triggered!")
                    break

        print("\nTraining completed!")
        return self.early_stopping

