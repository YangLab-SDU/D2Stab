"""
Structure prediction models.

This module contains model definitions for structure-based protein stability prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class DynamicConvFusion_pad(nn.Module):
    def __init__(self, d_seq, d_struct, kernel_size=3, out_dim=None):
        super().__init__()
        out_dim = out_dim or d_seq
        self.out_dim = out_dim
        self.k = kernel_size
        self.d_seq = d_seq

        # kernel & bias generators
        self.attn_score = nn.Linear(128, 1)
        self.kernel_gen = nn.Linear(d_struct, d_seq * self.k)
        self.bias_gen = nn.Linear(d_struct, d_seq)
        self.post = nn.Linear(d_seq, out_dim)

    def forward(self, D_sa, D_pro, pad_mask=None):
        """
        D_sa:  (B, L, Cs)
        D_pro: (B, L, Cm)
        pad_mask: (B, L), True = padding
        """
        B, L, Cs = D_sa.shape

        # ===== 1. masked global condition =====
        score = self.attn_score(D_pro)

        if pad_mask is not None:
            # mask padding positions (True = padding)
            score = score.masked_fill(
                pad_mask.unsqueeze(-1),
                -1e9
            )

        # attention weights
        alpha = torch.softmax(score, dim=1)   # (B, L, 1)

        # weighted sum
        cond = (alpha * D_pro).sum(dim=1)     # (B, Cm)

        # ===== 2. generate dynamic kernels =====
        kernels = self.kernel_gen(cond)       # (B, Cs * k)
        bias = self.bias_gen(cond)            # (B, Cs)

        # ===== 3. depthwise conv (per-sample) =====
        x = D_sa.permute(0, 2, 1)            # (B, Cs, L)
        out_list = []

        for b in range(B):
            kern_b = kernels[b].view(Cs, 1, self.k)
            bias_b = bias[b]
            xb = x[b:b + 1]                  # (1, Cs, L)

            yb = F.conv1d(
                xb,
                kern_b,
                bias=bias_b,
                padding=self.k // 2,
                groups=Cs
            )                                 # (1, Cs, L)

            out_list.append(yb)

        y = torch.cat(out_list, dim=0)        # (B, Cs, L)
        y = y.permute(0, 2, 1)               # (B, L, Cs)

        # ===== 4. mask padding positions =====
        if pad_mask is not None:
            y = y.masked_fill(
                pad_mask.unsqueeze(-1),
                0.0
            )

        # ===== 5. optional projection =====
        y = self.post(y)

        return y
    
# class StructureModel(nn.Module):
#     """
#     Base class for structure prediction models.
#     """

#     def __init__(self):
#         super().__init__()

#     def forward(self, batch):
#         """
#         Args:
#             batch: dict with relevant features

#         Returns:
#             predictions: tensor of predicted stability changes
#         """
#         raise NotImplementedError

class Conv1DEncoder(nn.Module):
    def __init__(self, in_dim, out_dim=128, kernel_size=15, num_layers=1):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv1d(
                in_channels=in_dim,
                out_channels=out_dim,
                kernel_size=kernel_size,
                padding=kernel_size // 2
            ),
            nn.ReLU()
        )

    def forward(self, x):
        """
        input:  x: [B, L, d]
        output: x: [B, L, out_dim]
        """
        x = x.permute(0, 2, 1)      # [B, d, L]

        x = self.net(x)             # [B, out_dim, L]

        x = x.permute(0, 2, 1)      # [B, L, out_dim]
        return x

class GlobalPool_BN(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, mask=None):
        """
        x:    (B, L, d)
        mask: (B, L),
        return: (B, 2d) = [mean || max]
        """
        B, L, d = x.shape

        if mask is None:
            mean_pool = x.mean(dim=1)
            max_pool = x.max(dim=1).values
        else:
            # (B, L, 1)
            maskk = ~mask
            mask_f = maskk.unsqueeze(-1).float()

            # ----- mean -----
            x_masked = x * mask_f
            denom = mask_f.sum(dim=1).clamp(min=1e-6)

            mean_pool = x_masked.sum(dim=1) / denom

            # ----- max -----
            # x_max = x.masked_fill(mask.unsqueeze(-1), -1e9)
            # max_pool = x_max.max(dim=1).values
            valid_mask = maskk.unsqueeze(-1)  # True = valid
            x_valid = torch.where(
                valid_mask,
                x,
                torch.full_like(x, -float("inf"))
            )
            max_pool = x_valid.max(dim=1).values
    
        # ----- concat -----
        return torch.cat([mean_pool, max_pool], dim=-1)
    
class StructureModel(nn.Module):
    """
    Simple structure model.
    """

    def __init__(self, d_model=128, nhead=8, num_layers=2, dropout=0.1):
        super().__init__()

        self.d_model = d_model
        self.nhead = nhead

        # Input projection
        self._1dcv = Conv1DEncoder(in_dim=1280, out_dim=d_model, kernel_size=15)
        self._1dcv_pro = Conv1DEncoder(in_dim=768, out_dim=d_model, kernel_size=15)
        # Transformer encoder
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(
            self.encoder_layer,
            num_layers=num_layers
        )
        self.fusion = DynamicConvFusion_pad(d_seq=d_model, d_struct=d_model, kernel_size=15, out_dim=d_model)
        # Output layer
        self.pool = GlobalPool_BN()
        self.mlp_fused = nn.Linear(d_model*2, 1)

    def forward(self, batch, is_outputs=False):
        """
        Args:
            batch: dict with features

        Returns:
            predictions: tensor of shape (B, 1)
        """
        diff_prosst = batch['prosst_mut'] - batch['prosst'] # (B, L, 768)
        diff_saprot = batch['saprot_mut'] - batch['saprot'] 

        diff_saprot = self._1dcv(diff_saprot) # (B, L, d_model)
        diff_prosst = self._1dcv_pro(diff_prosst) # (B, L, d_model)

        
        h = self.encoder(diff_saprot, src_key_padding_mask=batch['pad_mask']) # (B, L, d_model)
        # Combine
        combined = self.fusion(h, diff_prosst, batch['pad_mask'])

        # Pooling
        pooled = self.pool(combined, batch['pad_mask'])  # (B, d_model*2)

        # Predict
        predictions = self.mlp_fused(pooled)  # (B, 1)
        if is_outputs:
            return predictions, combined, pooled
        return predictions

