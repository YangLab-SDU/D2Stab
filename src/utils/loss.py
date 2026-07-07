"""
Loss functions for training.

This module contains loss function implementations for sequence and structure prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class MASSLoss_init(nn.Module):
    def __init__(self, memory_size=64, reg_strength=0.01, reg="l2",lam_a=0.01, is_sp=True, is_mse=True):
        super().__init__()
        self.memory_size = memory_size
        self.lam_a = lam_a
        self.reg_strength = reg_strength
        self.reg = reg
        self.is_sp = is_sp
        self.is_mse = is_mse

        self.register_buffer("pred_buffer", torch.zeros(memory_size))
        self.register_buffer("true_buffer", torch.zeros(memory_size))
        self.register_buffer("ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _dequeue_and_enqueue(self, pred, true, bb):
        batch_size = bb
        ptr = int(self.ptr)

        if ptr + batch_size <= self.memory_size:
            self.pred_buffer[ptr:ptr + batch_size] = pred.detach()
            self.true_buffer[ptr:ptr + batch_size] = true.detach()
        else:
            self.pred_buffer[0:batch_size] = pred.detach()
            self.true_buffer[0:batch_size] = true.detach()
            ptr = 0
            
        self.ptr[0] = (ptr + batch_size) % self.memory_size

    def forward(self, pred, true, is_train=True):

        
        # pred, true: [BatchSize, 1]
        p = pred.view(-1)
        t = true.view(-1)

        if is_train:
            self.pred_buffer = self.pred_buffer.to(pred.device)
            self.true_buffer = self.true_buffer.to(pred.device)

            combined_pred = torch.cat([p, self.pred_buffer]).view(1, -1)
            combined_true = torch.cat([t, self.true_buffer]).view(1, -1)
        else:
            combined_pred = p.view(1, -1)
            combined_true = t.view(1, -1)
        
        if self.is_sp:
            corr = spearman_loss(combined_pred, combined_true, self.reg_strength, self.reg)
            loss1 = 1 + corr
        else:
            loss1 = 0

        if is_train:
            self._dequeue_and_enqueue(p, t, pred.shape[0])
        
        if self.is_mse:
            loss2 = F.mse_loss(p, t)
        else:
            loss2 = 0

        loss = self.lam_a * loss1 + loss2

        return  loss

class MASSLoss_init_nomem(torch.nn.Module):
    def __init__(self, memory_size=64, reg_strength=0.01, reg="l2",lam_a=1, is_sp=True, lam_b=1,is_mse=True):
        super().__init__()
        self.memory_size = memory_size
        self.lam_a = lam_a
        self.reg_strength = reg_strength
        self.reg = reg
        self.is_sp = is_sp
        self.lam_b = lam_b
        self.is_mse = is_mse

    def forward(self, pred, true, is_train=True):

        
        # pred, true: [BatchSize, 1]
        p = pred.view(-1)
        t = true.view(-1)
        # 1. 拼接当前 batch 和记忆库中的样本
        # 只有在计算梯度时才保留当前 batch 的计算图
        combined_pred = p.view(1, -1)
        combined_true = t.view(1, -1)
        
        if self.is_sp:
            corr = spearman_loss(combined_pred, combined_true, self.reg_strength, self.reg)
            loss1 = 1 + corr
        else:
            loss1 = 0
        
        if self.is_mse:
            loss2 = F.mse_loss(p, t)
        else:
            loss2 = 0

        loss = self.lam_a * loss1 + loss2 * self.lam_b

        return  loss    


class SequenceLoss(nn.Module):
    """Loss function for sequence prediction tasks."""

    def __init__(self, loss_type="N_mass"):
        """
        Args:
            loss_type: type of loss - 'mse', 'mae', 'N_mass',or 'spearman'
        """
        super().__init__()
        self.loss_type = loss_type


    def forward(self, batch, model, is_train=True):
        """
        Args:
            batch: dict with features
            model: the model

        Returns:
            loss: computed loss
        """
        preds = model(batch)
        labels = batch.get('label', batch.get('labels', None))
        preds = preds.view(1, -1)
        labels = labels.view(1, -1)

        
        if labels is None:
            return torch.tensor(0.0, device=preds.device)

        if self.loss_type == "mse":
            loss = F.mse_loss(preds, labels)
        elif self.loss_type == "mae":
            loss = F.l1_loss(preds, labels)
        elif self.loss_type == "spearman":
            loss = -spearman_loss(preds, labels)
        elif self.loss_type == "N_mass":
            loss = F.mse_loss(preds, labels) + 1 + spearman_loss(preds, labels, 0.01, "l2")
        else:
            loss = F.mse_loss(preds, labels)

        return loss


class StructureLoss(nn.Module):
    """Loss function for structure prediction tasks."""

    def __init__(self, loss_type="mass"):
        """
        Args:
            loss_type: type of loss - 'mse', 'mae', 'mass', or 'spearman'
        """
        super().__init__()
        self.loss_type = loss_type
        self.loss_mass = MASSLoss_init()
    def forward(self, batch, model, is_train=True):
        """
        Args:
            batch: dict with features
            model: the model

        Returns:
            loss: computed loss
        """
        preds = model(batch)
        labels = batch.get('label', batch.get('labels', None))
  
        if labels is None:
            return torch.tensor(0.0, device=preds.device)

        if self.loss_type == "mse":
            loss = F.mse_loss(preds, labels)
        elif self.loss_type == "mae":
            loss = F.l1_loss(preds, labels)
        elif self.loss_type == "spearman":
            loss = -spearman_loss(preds, labels)
        elif self.loss_type == "mass":
            loss = self.loss_mass(preds, labels, is_train=is_train)
        else:
            loss = F.mse_loss(preds, labels)

        return loss





import src.utils.soft_rank_pytorch
# from metrics import _rank_data
def _find_repeats(data):

    temp = data.detach().clone()
    temp = temp.sort()[0]

    change = torch.cat([torch.tensor([True], device=temp.device), temp[1:] != temp[:-1]])
    unique = temp[change]
    change_idx = torch.cat([torch.nonzero(change), torch.tensor([[temp.numel()]], device=temp.device)]).flatten()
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
def spearman_loss(pred, true, regularization_strength, regularization):

    assert pred.device == true.device
    assert pred.shape == true.shape
    assert pred.shape[0] == 1
    assert pred.ndim == 2

    device = pred.device

    soft_pred = src.utils.soft_rank_pytorch.soft_rank(pred.cpu(), regularization_strength=regularization_strength, regularization=regularization).to(device)
    soft_true = _rank_data(true.squeeze(0)).to(device)
    # print('------')
    # print(soft_true)
    # print('------')

    preds_diff = soft_pred - soft_pred.mean()
    target_diff = soft_true - soft_true.mean()

    cov = (preds_diff * target_diff).mean()
    preds_std = torch.sqrt((preds_diff * preds_diff).mean())
    target_std = torch.sqrt((target_diff * target_diff).mean())

    spearman_corr = cov / (preds_std * target_std + 1e-6)
    return -spearman_corr


def pearson_loss(pred, true):
    """
    Pearson correlation loss.

    Args:
        pred: predicted values
        true: true values

    Returns:
        negative pearson correlation (to maximize)
    """
    assert pred.shape == true.shape

    preds_diff = pred - pred.mean()
    target_diff = true - true.mean()

    cov = (preds_diff * target_diff).mean()
    preds_std = torch.sqrt((preds_diff * preds_diff).mean())
    target_std = torch.sqrt((target_diff * target_diff).mean())

    return -cov / (preds_std * target_std + 1e-6)

