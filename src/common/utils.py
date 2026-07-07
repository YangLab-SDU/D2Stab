"""
Common utilities for the project.
"""

import torch
import torch.nn as nn
import numpy as np
import random
import os
from torchmetrics.functional import pearson_corrcoef, spearman_corrcoef
from scipy.stats import spearmanr, pearsonr, kendalltau
import lmdb
import pickle
import pandas as pd

def set_seed(seed: int = 678):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def pearson_corr(x, y, eps=1e-8):
    """Calculate Pearson correlation coefficient."""
    x = x - x.mean()
    y = y - y.mean()
    return (x * y).mean() / (x.std() * y.std() + eps)


def rmse(x, y):
    """Calculate Root Mean Squared Error."""
    return torch.sqrt(torch.mean((x - y) ** 2))


def calc_dir_rev_metrics_with_preds(true_l, pred_l):
    """
    Calculate metrics for direction/reverse predictions.

    Returns:
        pcc_dir, rmse_dir, pcc_rev, rmse_rev, pcc_all, rmse_all,
        pred_dir_list, pred_rev_list
    """
    true_dir = [true_l[i] for i in range(0, len(true_l), 2)]
    pred_dir = [pred_l[i] for i in range(0, len(pred_l), 2)]

    true_rev = [true_l[i] for i in range(1, len(true_l), 2)]
    pred_rev = [pred_l[i] for i in range(1, len(pred_l), 2)]

    true_dir_t = torch.cat(true_dir, dim=0).view(-1)
    pred_dir_t = torch.cat(pred_dir, dim=0).view(-1)

    true_rev_t = torch.cat(true_rev, dim=0).view(-1)
    pred_rev_t = torch.cat(pred_rev, dim=0).view(-1)

    true_all_t = torch.cat(true_l, dim=0).view(-1)
    pred_all_t = torch.cat(pred_l, dim=0).view(-1)

    pcc_dir = pearson_corrcoef(true_dir_t, pred_dir_t)
    rmse_dir = rmse(true_dir_t, pred_dir_t)

    pcc_rev = pearson_corrcoef(true_rev_t, pred_rev_t)
    rmse_rev = rmse(true_rev_t, pred_rev_t)

    pcc_all = pearson_corrcoef(true_all_t, pred_all_t)
    rmse_all = rmse(true_all_t, pred_all_t)

    pred_dir_list = pred_dir_t.detach().cpu().tolist()
    pred_rev_list = pred_rev_t.detach().cpu().tolist()

    scc_dir = spearman_corrcoef(true_dir_t, pred_dir_t)
    scc_rev = spearman_corrcoef(true_rev_t, pred_rev_t)

    return pcc_dir.item(), rmse_dir.item(), pcc_rev.item(), rmse_rev.item(), pcc_all.item(), rmse_all.item(), pred_dir_list, pred_rev_list, scc_dir.item(), scc_rev.item()


def calc_dir_metrics_with_preds_two(true_dir_l, pred_dir_l):
    """
    Calculate metrics for direction predictions.

    Returns:
        scc_dir, pcc_dir, rmse_dir, pred_dir_list
    """
    true_dir_t = torch.cat(true_dir_l, dim=0).view(-1)
    pred_dir_t = torch.cat(pred_dir_l, dim=0).view(-1)

    pcc_dir = pearson_corrcoef(true_dir_t, pred_dir_t)
    rmse_dir = rmse(true_dir_t, pred_dir_t)
    scc_dir = spearman_corrcoef(true_dir_t, pred_dir_t)

    pred_dir_list = pred_dir_t.detach().cpu().tolist()

    return scc_dir.item(), pcc_dir.item(), rmse_dir.item(), pred_dir_list



def make_optimizer(model, lr, optimizer_name="Adam"):
    """Create optimizer for model."""
    if optimizer_name == "Adam":
        print("Using Adam optimizer")
        optimizer = torch.optim.Adam(params=model.parameters(), lr=lr)
    elif optimizer_name == "AdamW":
        print("Using AdamW optimizer")
        optimizer = torch.optim.AdamW(params=model.parameters(), lr=lr, weight_decay=0.01)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    return optimizer


def make_scheduler(optimizer, lr, training_loader, epochs, scheduler_name="CosineLR", warm_up=5):
    """Create learning rate scheduler."""
    if scheduler_name == "OneCycleLR":
        print("Using OneCycleLR scheduler")
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=lr,
            steps_per_epoch=len(training_loader),
            epochs=epochs
        )
    elif scheduler_name == "ExponentialLR":
        print("Using ExponentialLR scheduler")
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.1, last_epoch=-1, verbose=False)
    elif scheduler_name == "CosineLR":
        print("Using CosineLR scheduler")
        num_epochs = epochs
        lr_min = 0.002 * lr
        warmup_lr_init = 0.01 * lr

        # Import here to avoid circular dependency
        from src.common.cosine_lr import CosineLRScheduler

        scheduler = CosineLRScheduler(
            optimizer,
            t_initial=num_epochs,
            lr_min=lr_min,
            t_mul=1.,
            decay_rate=0.1,
            warmup_lr_init=warmup_lr_init,
            warmup_t=warm_up,
            cycle_limit=1,
            t_in_epochs=True,
            noise_range_t=None,
            noise_pct=0.67,
            noise_std=1.,
            noise_seed=42,
        )
    else:
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")
    return scheduler


def spearman_corr(pred, true):
    """Calculate Spearman correlation coefficient."""
    assert pred.dtype == true.dtype
    assert pred.ndim <= 2 and true.ndim <= 2

    def _find_repeats(data):
        temp = data.detach().clone()
        temp = temp.sort()[0]
        change = torch.cat([
            torch.tensor([True], device=temp.device),
            temp[1:] != temp[:-1]
        ])
        unique = temp[change]
        change_idx = torch.cat([
            torch.nonzero(change),
            torch.tensor([[temp.numel()]], device=temp.device)
        ]).flatten()
        freq = change_idx[1:] - change_idx[:-1]
        atleast2 = freq > 1
        return unique[atleast2]

    def _rank_data(data):
        n = data.numel()
        rank = torch.empty_like(data)
        idx = data.argsort()
        rank[idx[:n]] = torch.arange(1, n + 1, dtype=data.dtype, device=data.device)

        repeats = _find_repeats(data)
        for r in repeats:
            condition = data == r
            rank[condition] = rank[condition].mean()
        return rank

    if pred.ndim == 1:
        pred = _rank_data(pred)
        true = _rank_data(true)
    else:
        pred = torch.stack([_rank_data(p) for p in pred.T]).T
        true = torch.stack([_rank_data(t) for t in true.T]).T

    preds_diff = pred - pred.mean(0)
    target_diff = true - true.mean(0)

    cov = (preds_diff * target_diff).mean(0)
    preds_std = torch.sqrt((preds_diff * preds_diff).mean(0))
    target_std = torch.sqrt((target_diff * target_diff).mean(0))

    spearman_corr_val = cov / (preds_std * target_std + 1e-6)
    return torch.clamp(spearman_corr_val, -1.0, 1.0)



def parse_to_protein_dict(y_true_dict, y_pred_dict):
    """
    将 mutation-level dict 转成 protein-level dict
    """
    protein_true = {}
    protein_pred = {}

    for key in y_pred_dict:
        # protein 名（取第一个字段）
        protein = key.split('_')[0]

        if protein not in protein_true:
            protein_true[protein] = []
            protein_pred[protein] = []

        protein_true[protein].append(float(y_true_dict[key]))
        protein_pred[protein].append(float(y_pred_dict[key]))

    return protein_true, protein_pred
def top_k_precision(y_true, y_pred, k, mode='max'):

    if mode == 'max':
        sort_order_true = -y_true
        sort_order_pred = -y_pred
    elif mode == 'min':
        sort_order_true = y_true
        sort_order_pred = y_pred
    else:
        raise ValueError("mode error")

    true_rank = np.argsort(np.argsort(sort_order_true)) + 1
    pred_rank = np.argsort(np.argsort(sort_order_pred)) + 1

    numerator = np.sum((pred_rank <= k) & (true_rank <= k))
    denominator = np.sum(pred_rank <= k)

    if denominator == 0:
        return 0.0

    return numerator / denominator

def compute_pearson(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if len(y_true) < 2:
        return np.nan
    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        return np.nan

    r, _ = pearsonr(y_true, y_pred)
    return float(r)

def evaluate_from_mutation_dict(
    y_true_dict,
    y_pred_dict,
    min_samples=10,
    save_csv_path="per_protein_metrics.csv",
    mode='max'
):


    y_true_p, y_pred_p = parse_to_protein_dict(y_true_dict, y_pred_dict)

    pearsons = []
    spearmans = []
    kendalls = []
    top5s = []
    top10s = []

    per_protein_records = []

    for protein in y_true_p:
        y_true = np.asarray(y_true_p[protein])
        y_pred = np.asarray(y_pred_p[protein])

        n = len(y_true)

        if n <= 1:
            r = np.nan
            rho = np.nan
        else:
            r = compute_pearson(y_true, y_pred)
            rho = spearmanr(y_true, y_pred)[0]

        per_protein_records.append({
            "protein": protein,
            "num_mutations": n,
            "scc": rho,
            "pcc": r
        })

        if n >= min_samples:
            tau = kendalltau(y_true, y_pred)[0]

            p5 = top_k_precision(y_true, y_pred, 5, mode=mode)
            p10 = top_k_precision(y_true, y_pred, 10, mode=mode)

            if not np.isnan(r):
                pearsons.append(r)
            if not np.isnan(rho):
                spearmans.append(rho)
            if not np.isnan(tau):
                kendalls.append(tau)
            if not np.isnan(p5):
                top5s.append(p5)
            if not np.isnan(p10):
                top10s.append(p10)
    if save_csv_path is not None:
        df = pd.DataFrame(per_protein_records)
        df = df.sort_values(by="num_mutations", ascending=False)
        df = df[["protein", "num_mutations", "scc", "pcc"]]

        df.to_csv(save_csv_path, index=False)

    def _mean_std(x):
        x = np.asarray(x)
        return {
            'mean': float(np.mean(x)) if len(x) > 0 else np.nan,
            'std': float(np.std(x)) if len(x) > 0 else np.nan
        }
    if min_samples == 10:
        return {
            'spearman': _mean_std(spearmans),
            'kendall':  _mean_std(kendalls),
            'pearson':  _mean_std(pearsons),
            'top5':     _mean_std(top5s),
            'top10':    _mean_std(top10s),
        }
    else:
        return {
            'spearman': _mean_std(spearmans),
            'kendall':  _mean_std(kendalls),
            'pearson':  _mean_std(pearsons),
            'top5':     _mean_std(top5s),
        }


# ========== Dataset Classes ==========


class LMDBBIGDataset(torch.utils.data.Dataset):
    def __init__(self, lmdb_path, subdir=False):
        self.subdir = subdir
        self.env = lmdb.open(
            lmdb_path,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
            subdir=self.subdir
        )
        with self.env.begin() as txn:
            self.length = txn.stat()["entries"]

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        with self.env.begin() as txn:
            if self.subdir:
                key = f"{idx:08}".encode("ascii")      
            else:
                key = f"{idx:09d}".encode("ascii")
            sample = pickle.loads(txn.get(key))
        return sample

# ========== Collate Functions ==========

def collate_mutation_features_struct(batch):
    """
    Collate function for mutation features.

    Args:
        batch: list of dict with keys:
            'saprot', 'saprot_mut', 'prosst',
            'prosst_mut', 'pad_mask', 'label'

    Returns:
        dict:
            {
                'saprot': [B, Lmax, d_sa],
                'saprot_mut': [B, Lmax, d_sa],
                'prosst': [B, Lmax, d_pro],
                'prosst_mut': [B, Lmax, d_pro],
                'pad_mask': [B, Lmax],   # True = padding
                'label': [B, 1],
            }
    """
    import torch

    B = len(batch)
    lengths = [item["saprot"].shape[0] for item in batch]
    Lmax = max(lengths)

    d_sa = batch[0]["saprot"].shape[-1]
    d_pro = batch[0]["prosst"].shape[-1]

    saprot_pad = torch.zeros(B, Lmax, d_sa)
    saprot_mut_pad = torch.zeros(B, Lmax, d_sa)

    prosst_pad = torch.zeros(B, Lmax, d_pro)
    prosst_mut_pad = torch.zeros(B, Lmax, d_pro)

    # True = padding
    pad_mask = torch.ones(B, Lmax, dtype=torch.bool)

    labels = torch.zeros(B, 1)

    for i, item in enumerate(batch):
        Li = item["saprot"].shape[0]

        saprot_pad[i, :Li] = item["saprot"]
        saprot_mut_pad[i, :Li] = item["saprot_mut"]

        prosst_pad[i, :Li] = item["prosst"]
        prosst_mut_pad[i, :Li] = item["prosst_mut"]

        # 有效位置设 False
        pad_mask[i, :Li] = False

        labels[i] = item["label"]

    return {
        "saprot": saprot_pad,
        "saprot_mut": saprot_mut_pad,
        "prosst": prosst_pad,
        "prosst_mut": prosst_mut_pad,
        "pad_mask": pad_mask,   # True = padding
        "label": labels,
    }
from torch.nn.utils.rnn import pad_sequence

def collate_mutation_features_seq(batch_list, pad_value=0.0):
    """
    Collate function for mutation features.

    """
    B = len(batch_list)
    lengths = torch.tensor(
        [s["s_s"].shape[0] for s in batch_list],
        dtype=torch.long
    )
    L_max = lengths.max().item()

    # -------------------------
    # padding helper (L x d)
    # -------------------------
    def pad_feat(key, pad_val=pad_value):
        return pad_sequence(
            [s[key].clone().detach() for s in batch_list],
            batch_first=True,
            padding_value=pad_val
        )

    s_s = pad_feat("s_s")
    s_s_mut = pad_feat("s_s_mut")

    d_z = batch_list[0]["s_z"].shape[-1]

    s_z = torch.zeros(
        (B, L_max, L_max, d_z),
        dtype=batch_list[0]["s_z"].dtype
    )
    s_z_mut = torch.zeros_like(s_z)

    for i, s in enumerate(batch_list):
        L = s["s_z"].shape[0]
        s_z[i, :L, :L] = s["s_z"]
        s_z_mut[i, :L, :L] = s["s_z_mut"]

    # -------------------------
    # True = valid
    # -------------------------
    padding_mask = (
        torch.arange(L_max)
        .unsqueeze(0)
        .expand(B, L_max)
        < lengths.unsqueeze(1)
    )

    pair_mask = padding_mask.unsqueeze(2) & padding_mask.unsqueeze(1)
    # (B, L, L)

    y = torch.stack(
        [s["label"].clone().detach() for s in batch_list],
        dim=0
    ).view(-1)

    mut_idx = torch.tensor(
        [s["mut_list"][0].item() for s in batch_list],
        dtype=torch.long
    )

    mut_num = torch.stack(
        [torch.tensor(s["mut_info"], dtype=torch.long) for s in batch_list],
        dim=0
    )

    batch = {
        "x": s_s,
        "x_mut": s_s_mut,
        "z": s_z,
        "z_mut": s_z_mut,
        "node_mask": padding_mask,
        "pair_mask": pair_mask,
        "mut_idx": mut_idx,
        "mut_num": mut_num,
        "label": y
    }
    return batch


def collate_mutation_features_combined(batch_list, pad_value=0.0):
    """
    Combined Collate function for both structure and sequence mutation features.

    Args:
        batch_list: list of dict containing all keys from both structure and sequence datasets.
        pad_value: float, padding value used for variable-length 1D sequence features.

    Returns:
        dict: Combined batched tensors with separated masks.
    """
    B = len(batch_list)
    
    # 1. Calculate maximum sequence length
    lengths = torch.tensor(
        [item["saprot"].shape[0] for item in batch_list], 
        dtype=torch.long
    )
    L_max = lengths.max().item()

    # ---- Structure Features Initialization ----
    d_sa = batch_list[0]["saprot"].shape[-1]
    d_pro = batch_list[0]["prosst"].shape[-1]

    saprot_pad = torch.zeros(B, L_max, d_sa)
    saprot_mut_pad = torch.zeros(B, L_max, d_sa)
    prosst_pad = torch.zeros(B, L_max, d_pro)
    prosst_mut_pad = torch.zeros(B, L_max, d_pro)

    # Structure Mask: True = padding
    struct_pad_mask = torch.ones(B, L_max, dtype=torch.bool)

    # ---- Sequence 2D Features Initialization ----
    d_z = batch_list[0]["s_z"].shape[-1]
    s_z = torch.zeros((B, L_max, L_max, d_z), dtype=batch_list[0]["s_z"].dtype)
    s_z_mut = torch.zeros_like(s_z)

    # Initialize labels and other mutation info tensors
    labels = torch.zeros(B, 1)  # Keeps [B, 1] shape from the structure function
    mut_idx = torch.zeros(B, dtype=torch.long)
    
    # ---- Loop for Padding (1D/2D Matrix Filling) ----
    for i, item in enumerate(batch_list):
        Li = item["saprot"].shape[0]

        # Fill structure features
        saprot_pad[i, :Li] = item["saprot"]
        saprot_mut_pad[i, :Li] = item["saprot_mut"]
        prosst_pad[i, :Li] = item["prosst"]
        prosst_mut_pad[i, :Li] = item["prosst_mut"]

        # Set valid positions to False for structure padding mask
        struct_pad_mask[i, :Li] = False

        # Fill sequence 2D features
        s_z[i, :Li, :Li] = item["s_z"]
        s_z_mut[i, :Li, :Li] = item["s_z_mut"]

        # Fill labels and mutation indices
        labels[i] = item["label"]
        mut_idx[i] = item["mut_list"][0].item()

    # ---- Sequence 1D Features Quick Padding ----
    def pad_feat(key, pad_val=pad_value):
        return pad_sequence(
            [s[key].clone().detach() for s in batch_list],
            batch_first=True,
            padding_value=pad_val
        )

    s_s = pad_feat("s_s")
    s_s_mut = pad_feat("s_s_mut")

    # ---- Sequence Mask: True = valid ----
    seq_valid_mask = (
        torch.arange(L_max)
        .unsqueeze(0)
        .expand(B, L_max)
        < lengths.unsqueeze(1)
    )
    pair_mask = seq_valid_mask.unsqueeze(2) & seq_valid_mask.unsqueeze(1)

    # Stack mutation counts info
    mut_num = torch.stack(
        [torch.tensor(s["mut_info"], dtype=torch.long) for s in batch_list],
        dim=0
    )

    # ---- Assemble Final Dictionary ----
    return {
        # Structure features
        "saprot": saprot_pad,
        "saprot_mut": saprot_mut_pad,
        "prosst": prosst_pad,
        "prosst_mut": prosst_mut_pad,
        
        # Sequence features
        "x": s_s,
        "x_mut": s_s_mut,
        "z": s_z,
        "z_mut": s_z_mut,
        "pair_mask": pair_mask,
        "mut_idx": mut_idx,
        "mut_num": mut_num,
        
        # Separated Masks
        "pad_mask": struct_pad_mask,  # True = padding
        "node_mask": seq_valid_mask,    # True = valid (originally node_mask)
        
        # Unified Label
        "label": labels
    }
