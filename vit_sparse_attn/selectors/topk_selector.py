"""
TopK Selector：最简单的 oracle baseline。

直接计算全量 QK 分数，取每个 query 的 top-k key（绝对最优选择）。
用于消融实验，量化 Quest 近似引入的选择误差上限。
注意：计算量与标准注意力相同，仅用于对比研究，不做推理加速。
"""

import math
import torch

from .base_selector import BaseSelector


class TopKSelector(BaseSelector):
    """
    Args:
        token_budget: 每个 query 保留的 key token 数
        always_keep_cls: 始终保留 cls token（位置 0）
    """

    def __init__(self, token_budget: int, always_keep_cls: bool = True):
        super().__init__()
        self.token_budget = token_budget
        self.always_keep_cls = always_keep_cls

    def forward(self, q: torch.Tensor, k: torch.Tensor):
        B, H, N_q, D = q.shape
        N_k = k.shape[2]

        if self.token_budget >= N_k:
            return torch.ones(B, H, N_q, N_k, dtype=torch.bool, device=q.device), None

        scale = 1.0 / math.sqrt(D)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # [B, H, N_q, N_k]

        k_sel = min(self.token_budget, N_k)
        _, top_idx = torch.topk(scores, k=k_sel, dim=-1)  # [B, H, N_q, k_sel]

        mask = torch.zeros(B, H, N_q, N_k, dtype=torch.bool, device=q.device)
        mask.scatter_(-1, top_idx, True)

        if self.always_keep_cls and N_k > 0:
            mask[:, :, :, 0] = True

        # 返回 mask 和 scores（供 Attention 层复用，避免重复计算 Q@K）
        return mask, scores
