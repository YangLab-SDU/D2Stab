"""
Sequence prediction models.

This module contains model definitions for sequence-based protein stability prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.struct_models import Conv1DEncoder
# class Conv1DEncoder(nn.Module):
#     def __init__(self, in_dim, out_dim=128, kernel_size=15, num_layers=1):
#         super().__init__()

#         self.net = nn.Sequential(
#             nn.Conv1d(
#                 in_channels=in_dim,
#                 out_channels=out_dim,
#                 kernel_size=kernel_size,
#                 padding=kernel_size // 2
#             ),
#             nn.ReLU()
#         )

#     def forward(self, x):
#         """
#         input:  x: [B, L, d]
#         output: x: [B, L, out_dim]
#         """
#         x = x.permute(0, 2, 1)      # [B, d, L]

#         x = self.net(x)             # [B, out_dim, L]

#         x = x.permute(0, 2, 1)      # [B, L, out_dim]
#         return x

class ProteinPolaLinearAttention(nn.Module):

    def __init__(
        self,
        dim,
        num_heads=8,
        kernel_size=5,
        alpha=4
    ):
        super().__init__()

        assert dim % num_heads == 0

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.alpha = alpha

        self.qg = nn.Linear(dim, 2 * dim, bias=False)
        self.kv = nn.Linear(dim, 2 * dim, bias=False)

        # learnable polarity power
        self.power = nn.Parameter(
            torch.zeros(1, num_heads, 1, self.head_dim)
        )

        # per-head scale (FIXED)
        self.scale = nn.Parameter(
            torch.zeros(1, num_heads, 1, self.head_dim)
        )

        # depthwise conv (local structure bias)
        self.dwc = nn.Conv1d(
            self.head_dim,
            self.head_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=self.head_dim
        )


    def forward(self, x, mask=None):
        """
        x : [B, L, C]
        mask : [B, L]  (1=valid)

        return
        attn : [B, L, L, heads]
        """

        B, L, C = x.shape

        # -------------------
        # q g
        # -------------------

        q, g = self.qg(x).reshape(B, L, 2, C).unbind(2)

        # -------------------
        # k v
        # -------------------

        kv = self.kv(x).reshape(B, L, 2, C)
        kv = kv.permute(2, 0, 1, 3)

        k, v = kv[0], kv[1]

        # -------------------
        # split heads
        # -------------------

        q = q.reshape(B, L, self.num_heads, self.head_dim).permute(0,2,1,3)
        k = k.reshape(B, L, self.num_heads, self.head_dim).permute(0,2,1,3)

        # [B, heads, L, d]

        # -------------------
        # scale + power
        # -------------------

        scale = F.softplus(self.scale)
        power = 1 + self.alpha * torch.sigmoid(self.power)

        q = q / scale
        k = k / scale

        kernel = F.relu

        # polarity feature map
        q_pos = kernel(q) ** power
        q_neg = kernel(-q) ** power

        k_pos = kernel(k) ** power
        k_neg = kernel(-k) ** power

        q_sim = torch.cat([q_pos, q_neg], dim=-1)
        k_sim = torch.cat([k_pos, k_neg], dim=-1)

        # -------------------
        # similarity
        # -------------------

        attn = torch.matmul(
            q_sim,
            k_sim.transpose(-2, -1)
        )  # [B, heads, L, L]

        attn = attn / (q_sim.shape[-1] ** 0.5)

        # -------------------
        # mask
        # -------------------

        if mask is not None:

            mask_k = mask[:, None, None, :]  # [B,1,1,L]

            attn = attn.masked_fill(mask_k == 0, -1e9)

        # -------------------
        # softmax
        # -------------------

        attn = F.softmax(attn, dim=-1)

        # -------------------
        # return format
        # -------------------

        return attn.permute(0,2,3,1)  # [B,L,L,heads]
class NodePairPolaAttentionBlock(nn.Module):
    def __init__(self, node_dim, n_head, pair_dim):
        super().__init__()

        self.node_dim = node_dim
        self.n_head = n_head
        self.head_dim = node_dim // n_head

        # ====================================================
        # NEW: Pola Attention
        # ====================================================

        self.node_attention = ProteinPolaLinearAttention(
            dim=node_dim,
            num_heads=n_head
        )

        # ====================================================
        # pair -> alpha
        # ====================================================

        self.pair2alpha = nn.Linear(pair_dim, n_head, bias=False)

        self.conv2dalpha = nn.Sequential(
            nn.InstanceNorm2d(n_head * 2),
            nn.Conv2d(n_head * 2, n_head, 3, 1, 1),
            nn.LeakyReLU()
        )

        # ====================================================
        # output
        # ====================================================

        self.value = nn.Linear(node_dim, node_dim, bias=False)

        self.out_transform = nn.Sequential(
            nn.LayerNorm(n_head * pair_dim + node_dim),
            nn.Linear(n_head * pair_dim + node_dim, node_dim * 2),
            nn.LayerNorm(node_dim * 2),
            nn.LeakyReLU(),
            nn.Linear(node_dim * 2, node_dim)
        )

        self.layer_norm = nn.LayerNorm(node_dim)

        self.alpha2pair = nn.Sequential(
            nn.InstanceNorm2d(n_head + pair_dim),
            nn.Conv2d(n_head + pair_dim, pair_dim, 3, 1, 1),
            nn.LeakyReLU()
        )

    # ====================================================
    # utils
    # ====================================================

    @staticmethod
    def _heads(x, n_head, n_ch):
        s = list(x.shape)[:-1] + [n_head, n_ch]
        return x.view(*s)

    # ====================================================
    # pair -> alpha
    # ====================================================

    def _pair2alpha(self, z):
        return self.pair2alpha(z)

    # ====================================================
    # node aggregation
    # ====================================================

    def _node_aggregation(self, alpha, x, node_mask):

        N, L, _ = x.shape

        value_l = self._heads(self.value(x), self.n_head, self.head_dim)
        value_l = value_l.permute(0, 2, 1, 3)

        if node_mask is not None:
            value_l = value_l * node_mask[:, None, :, None].float()

        x_new = torch.matmul(
            alpha.permute(0, 3, 1, 2),
            value_l
        )

        x_new = x_new.permute(0, 2, 1, 3).contiguous()
        x_new = x_new.view(N, L, self.node_dim)

        return x_new

    # ====================================================
    # pair aggregation
    # ====================================================

    def _pair_aggregation(self, alpha, z, pair_mask):

        node_from_pair = alpha.unsqueeze(-1) * z.unsqueeze(-2)

        if pair_mask is not None:
            node_from_pair = node_from_pair * pair_mask.unsqueeze(-1).unsqueeze(-1).float()

        node_from_pair = node_from_pair.sum(dim=2)
        node_from_pair = node_from_pair.reshape(z.shape[0], z.shape[1], -1)

        return node_from_pair

    # ====================================================
    # forward
    # ====================================================

    def forward(self, x, z, node_mask=None, pair_mask=None):

        """
        x : [N, L, node_dim]
        z : [N, L, L, pair_dim]
        """

        # ============================================
        # alpha from node (NEW)
        # ============================================

        alpha_from_node = self.node_attention(x, node_mask)

        # ============================================
        # alpha from pair
        # ============================================

        alpha_from_pair = self._pair2alpha(z)

        # ============================================
        # fusion
        # ============================================

        alpha = self.conv2dalpha(
            torch.cat((alpha_from_pair, alpha_from_node), dim=-1)
            .permute(0, 3, 1, 2)
        ).permute(0, 2, 3, 1)

        if pair_mask is not None:
            alpha = alpha * pair_mask.unsqueeze(-1).float()

        # ============================================
        # aggregation
        # ============================================

        node_from_node = self._node_aggregation(alpha, x, node_mask)

        node_from_pair = self._pair_aggregation(alpha, z, pair_mask)

        # ============================================
        # node update
        # ============================================

        x_out = self.out_transform(
            torch.cat([node_from_pair, node_from_node], dim=-1)
        )

        x = self.layer_norm(x + x_out)

        # ============================================
        # pair update
        # ============================================

        z_new = self.alpha2pair(
            torch.cat((z, alpha), dim=-1).permute(0, 3, 1, 2)
        ).permute(0, 2, 3, 1)

        if pair_mask is not None:
            z_new = z_new * pair_mask.unsqueeze(-1).float()

        return x, z_new
    

class NodePairPolaEncoder(nn.Module):
    def __init__(
        self,
        node_dim,
        pair_dim,
        n_head,
        n_layer
    ):
        super().__init__()

        self.n_layer = n_layer

        self.layers = nn.ModuleList([
            NodePairPolaAttentionBlock(
                node_dim=node_dim,
                n_head=n_head,
                pair_dim=pair_dim
            )
            for _ in range(n_layer)
        ])

    def forward(
        self,
        x,
        z,
        node_mask=None,
        pair_mask=None,
        return_intermediate=False
    ):
        """
        x : [N, L, node_dim]
        z : [N, L, L, pair_dim]
        node_mask : [N, L] or None
        pair_mask : [N, L, L] or None

        return_intermediate : bool
            True -> 返回每一层的 (x, z)
        """

        if return_intermediate:
            xs, zs = [], []

        for layer in self.layers:
            x, z = layer(
                x,
                z,
                node_mask=node_mask,
                pair_mask=pair_mask
            )

            if return_intermediate:
                xs.append(x)
                zs.append(z)

        if return_intermediate:
            return x, z, xs, zs

        return x, z
class NodePairAttentionBlock(nn.Module):
    def __init__(self, node_dim, n_head, pair_dim):
        super().__init__()

        self.node_dim = node_dim
        self.n_head = n_head
        self.head_dim = node_dim // n_head

        # ========= node / pair -> alpha =========
        self.query = nn.Linear(node_dim, self.head_dim * n_head, bias=False)
        self.key = nn.Linear(node_dim, self.head_dim * n_head, bias=False)
        self.value = nn.Linear(node_dim, self.head_dim * n_head, bias=False)

        self.pair2alpha = nn.Linear(pair_dim, n_head, bias=False)

        self.conv2dalpha = nn.Sequential(
            nn.InstanceNorm2d(n_head * 2),
            nn.Conv2d(n_head * 2, n_head, 3, 1, 1),
            nn.LeakyReLU()
        )

        # ========= output =========
        self.out_transform = nn.Sequential(
            nn.LayerNorm(n_head * pair_dim + node_dim),
            nn.Linear(n_head * pair_dim + node_dim, node_dim * 2),
            nn.LayerNorm(node_dim * 2),
            nn.LeakyReLU(),
            nn.Linear(node_dim * 2, node_dim)
        )

        self.layer_norm = nn.LayerNorm(node_dim)

        self.alpha2pair = nn.Sequential(
            nn.InstanceNorm2d(n_head + pair_dim),
            nn.Conv2d(n_head + pair_dim, pair_dim, 3, 1, 1),
            nn.LeakyReLU()
        )

    # ============================================================
    # utils
    # ============================================================
    @staticmethod
    def _heads(x, n_head, n_ch):
        s = list(x.shape)[:-1] + [n_head, n_ch]
        return x.view(*s)

    # ============================================================
    # alpha construction
    # ============================================================
    def _node2alpha(self, x):
        """
        x : [N, L, node_dim]
        return : [N, L, L, n_head]
        """
        query_l = self._heads(self.query(x), self.n_head, self.head_dim)
        key_l = self._heads(self.key(x), self.n_head, self.head_dim)

        query_l = query_l.permute(0, 2, 1, 3)
        key_l = key_l.permute(0, 2, 3, 1)

        alpha = torch.matmul(query_l, key_l) / torch.sqrt(
            torch.tensor(self.head_dim, device=x.device, dtype=torch.float32)
        )

        return alpha.permute(0, 2, 3, 1)

    def _pair2alpha(self, z):
        """
        z : [N, L, L, pair_dim]
        """
        return self.pair2alpha(z)

    # ============================================================
    # aggregation
    # ============================================================
    def _node_aggregation(self, alpha, x, node_mask):
        """
        alpha : [N, L, L, n_head]
        x     : [N, L, node_dim]
        """
        N, L, _ = x.shape

        value_l = self._heads(self.value(x), self.n_head, self.head_dim)
        value_l = value_l.permute(0, 2, 1, 3)

        if node_mask is not None:
            value_l = value_l * node_mask[:, None, :, None].float()

        x_new = torch.matmul(
            alpha.permute(0, 3, 1, 2),
            value_l
        )

        x_new = x_new.permute(0, 2, 1, 3).contiguous()
        x_new = x_new.view(N, L, self.node_dim)
        return x_new

    def _pair_aggregation(self, alpha, z, pair_mask):
        """
        alpha : [N, L, L, n_head]
        z     : [N, L, L, pair_dim]
        """
        node_from_pair = alpha.unsqueeze(-1) * z.unsqueeze(-2)

        if pair_mask is not None:
            node_from_pair = node_from_pair * pair_mask.unsqueeze(-1).unsqueeze(-1).float()

        node_from_pair = node_from_pair.sum(dim=2)
        node_from_pair = node_from_pair.reshape(z.shape[0], z.shape[1], -1)
        return node_from_pair

    # ============================================================
    # forward
    # ============================================================
    def forward(self, x, z, node_mask=None, pair_mask=None):
        """
        x : [N, L, node_dim]
        z : [N, L, L, pair_dim]
        node_mask : [N, L] or None
        pair_mask : [N, L, L] or None
        """

        # -------- alpha construction --------
        alpha_from_node = self._node2alpha(x)
        alpha_from_pair = self._pair2alpha(z)

        alpha = self.conv2dalpha(
            torch.cat((alpha_from_pair, alpha_from_node), dim=-1)
            .permute(0, 3, 1, 2)
        ).permute(0, 2, 3, 1)

        if pair_mask is not None:
            alpha = alpha * pair_mask.unsqueeze(-1).float()

        # -------- aggregation --------
        node_from_node = self._node_aggregation(alpha, x, node_mask)
        node_from_pair = self._pair_aggregation(alpha, z, pair_mask)

        # -------- node update --------
        x_out = self.out_transform(
            torch.cat([node_from_pair, node_from_node], dim=-1)
        )
        x = self.layer_norm(x + x_out)

        # -------- pair update --------
        z_new = self.alpha2pair(
            torch.cat((z, alpha), dim=-1).permute(0, 3, 1, 2)
        ).permute(0, 2, 3, 1)

        if pair_mask is not None:
            z_new = z_new * pair_mask.unsqueeze(-1).float()

        return x, z_new
class NodePairEncoder(nn.Module):
    def __init__(
        self,
        node_dim,
        pair_dim,
        n_head,
        n_layer
    ):
        super().__init__()

        self.n_layer = n_layer

        self.layers = nn.ModuleList([
            NodePairAttentionBlock(
                node_dim=node_dim,
                n_head=n_head,
                pair_dim=pair_dim
            )
            for _ in range(n_layer)
        ])

    def forward(
        self,
        x,
        z,
        node_mask=None,
        pair_mask=None,
        return_intermediate=False
    ):
        """
        x : [N, L, node_dim]
        z : [N, L, L, pair_dim]
        node_mask : [N, L] or None
        pair_mask : [N, L, L] or None

        return_intermediate : bool
            True -> 返回每一层的 (x, z)
        """

        if return_intermediate:
            xs, zs = [], []

        for layer in self.layers:
            x, z = layer(
                x,
                z,
                node_mask=node_mask,
                pair_mask=pair_mask
            )

            if return_intermediate:
                xs.append(x)
                zs.append(z)

        if return_intermediate:
            return x, z, xs, zs

        return x, z




class SequenceModel_qkv(nn.Module):
    """
    Simple sequence model using qkv attention mechanisms.
    """

    def __init__(self, d_model=128, nhead=8, num_layers=3, pair_dim=32, is_ss=False):
        super().__init__()

        self.d_model = d_model
        self.nhead = nhead
        self.is_ss = is_ss
        self.geo_encoder = NodePairEncoder(node_dim=d_model, n_head=nhead, pair_dim=pair_dim, n_layer=num_layers)
        # Input embedding layers
        if self.is_ss:
            self._1dcv = Conv1DEncoder(in_dim=1024, out_dim=128, kernel_size=15)
        else:
            self._1dcv = Conv1DEncoder(in_dim=1280, out_dim=128, kernel_size=15)

        self._pair_trans = nn.Linear(128, pair_dim)
        # Output layer
        self.mlp = nn.Sequential(
            nn.Linear(128, 128),
            nn.Linear(128, 64),
            nn.LeakyReLU(),
            nn.Linear(64, 1),
        )
    
    def forward(self, batch, is_outputs=False):
        """
        Args:
            batch: dict with keys 'x', 'x_mut' ..

        Returns:
            predictions: tensor of shape (B, 1)
        """
 
        x = self._1dcv(batch['x'])
        z = self._pair_trans(batch['z'])
        x_mut = self._1dcv(batch['x_mut'])
        z_mut = self._pair_trans(batch['z_mut'])

        # Embed
        pair_mask = None
        node_mask = batch['node_mask']
        if node_mask is not None:
            pair_mask = node_mask[:, :, None] & node_mask[:, None, :]
            z = z * pair_mask.unsqueeze(-1).float()
            z_mut = z_mut * pair_mask.unsqueeze(-1).float()

        x, z = self.geo_encoder(x, z, node_mask, pair_mask)
        x_mut, z_mut = self.geo_encoder(x_mut, z_mut, node_mask, pair_mask)
        mut_em = x_mut - x

        batch_idx = torch.arange(mut_em.size(0), device=mut_em.device)
        output = mut_em[batch_idx, batch['mut_idx'], :]

        # Predict
        predictions = self.mlp(output)  # (B, 1)
        if is_outputs:
            return predictions, mut_em

        return predictions

class SequenceModel(nn.Module):
    """
    Simple sequence model using pola attention mechanisms.
    """

    def __init__(self, d_model=128, nhead=8, num_layers=3, pair_dim=32, is_ss=False):
        super().__init__()

        self.d_model = d_model  # 模型的维度
        self.nhead = nhead      # 注意力头的数量
        self.is_ss = is_ss      # 是否为单序列标志
        self.geo_encoder = NodePairPolaEncoder(node_dim=d_model, n_head=nhead, pair_dim=pair_dim, n_layer=num_layers)
        # Input embedding layers
        if self.is_ss:
            self._1dcv = Conv1DEncoder(in_dim=1024, out_dim=128, kernel_size=15)
        else:
            self._1dcv = Conv1DEncoder(in_dim=1280, out_dim=128, kernel_size=15)

        self._pair_trans = nn.Linear(128, pair_dim)
        # Output layer
        self.mlp = nn.Sequential(
            nn.Linear(128, 128),
            nn.Linear(128, 64),
            nn.LeakyReLU(),
            nn.Linear(64, 1),
        )
    
    def forward(self, batch, is_outputs=False):
        """
        Args:
            batch: dict with keys 'x', 'x_mut' ..

        Returns:
            predictions: tensor of shape (B, 1)
        """
 
        x = self._1dcv(batch['x'])
        z = self._pair_trans(batch['z'])
        x_mut = self._1dcv(batch['x_mut'])
        z_mut = self._pair_trans(batch['z_mut'])

        # Embed
        pair_mask = None
        node_mask = batch['node_mask']
        if node_mask is not None:
            pair_mask = node_mask[:, :, None] & node_mask[:, None, :]
            z = z * pair_mask.unsqueeze(-1).float()
            z_mut = z_mut * pair_mask.unsqueeze(-1).float()

        x, z = self.geo_encoder(x, z, node_mask, pair_mask)
        x_mut, z_mut = self.geo_encoder(x_mut, z_mut, node_mask, pair_mask)
        mut_em = x_mut - x

        batch_idx = torch.arange(mut_em.size(0), device=mut_em.device)
        output = mut_em[batch_idx, batch['mut_idx'], :]

        # Predict
        predictions = self.mlp(output)  # (B, 1)
        if is_outputs:
            return predictions, mut_em, output

        return predictions

class SequenceModel_pola(nn.Module):
    """
    Simple sequence model using pola attention mechanisms.
    """

    def __init__(self, d_model=128, nhead=8, num_layers=3, pair_dim=32, is_ss=False):
        super().__init__()

        self.d_model = d_model  # 模型的维度
        self.nhead = nhead      # 注意力头的数量
        self.is_ss = is_ss      # 是否为单序列标志
        self.geo_encoder = NodePairPolaEncoder(node_dim=d_model, n_head=nhead, pair_dim=pair_dim, n_layer=num_layers)
        # Input embedding layers
        if self.is_ss:
            self._1dcv = Conv1DEncoder(in_dim=1024, out_dim=128, kernel_size=15)
        else:
            self._1dcv = Conv1DEncoder(in_dim=1280, out_dim=128, kernel_size=15)

        self._pair_trans = nn.Linear(128, pair_dim)
        # Output layer
        self.mlp = nn.Sequential(
            nn.Linear(128, 128),
            nn.Linear(128, 64),
            nn.LeakyReLU(),
            nn.Linear(64, 1),
        )
    
    def forward(self, batch, is_outputs=False):
        """
        Args:
            batch: dict with keys 'x', 'x_mut' ..

        Returns:
            predictions: tensor of shape (B, 1)
        """
 
        x = self._1dcv(batch['x'])
        z = self._pair_trans(batch['z'])
        x_mut = self._1dcv(batch['x_mut'])
        z_mut = self._pair_trans(batch['z_mut'])

        # Embed
        pair_mask = None
        node_mask = batch['node_mask']
        if node_mask is not None:
            pair_mask = node_mask[:, :, None] & node_mask[:, None, :]
            z = z * pair_mask.unsqueeze(-1).float()
            z_mut = z_mut * pair_mask.unsqueeze(-1).float()

        x, z = self.geo_encoder(x, z, node_mask, pair_mask)
        x_mut, z_mut = self.geo_encoder(x_mut, z_mut, node_mask, pair_mask)
        mut_em = x_mut - x

        batch_idx = torch.arange(mut_em.size(0), device=mut_em.device)
        output = mut_em[batch_idx, batch['mut_idx'], :]

        # Predict
        predictions = self.mlp(output)  # (B, 1)
        if is_outputs:
            return predictions, mut_em, output

        return predictions