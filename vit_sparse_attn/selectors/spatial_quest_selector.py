"""
Spatial Quest Selector：考虑 2D 空间结构的 Quest Selector。

ViT 将图像切成 H_p × W_p 个 patch（通常 14×14=196，加上 cls token 共 197）。
普通 Quest 按 token 序号切 chunk，不感知相邻 patch 的空间关系。
Spatial Quest 改为按 2D 网格划分矩形 window 作为 chunk，使每个 chunk
内部的 patch 在空间上连续，更符合图像的局部相关性先验。

对于序号 = 0 的 cls token，单独处理（始终选中或单独参与计算）。
"""

import math
from typing import Optional, Tuple

import torch

from .base_selector import BaseSelector


class SpatialQuestSelector(BaseSelector):
    """
    按 2D 窗口切 chunk 的 Quest Selector。

    Args:
        token_budget:   每个 query 最多关注多少个 key token（不含 cls）
        grid_size:      图像的 patch 网格边长，默认 14（对应 224/16）
        window_size:    2D 窗口边长（以 patch 为单位），默认 4 → 4×4=16 patch/chunk
        always_keep_cls: 始终保留 cls token（位置 0）
    """

    def __init__(
        self,
        token_budget: int,
        grid_size: int = 14,
        window_size: int = 4,
        always_keep_cls: bool = True,
    ):
        super().__init__()
        self.token_budget = token_budget
        self.grid_size = grid_size
        self.window_size = window_size
        self.always_keep_cls = always_keep_cls

        # 预计算各 chunk 对应的 patch 序号列表（不含 cls token）
        self._chunk_indices: list[list[int]] = self._build_chunk_indices(
            grid_size, window_size
        )

    @staticmethod
    def _build_chunk_indices(grid_size: int, window_size: int) -> list[list[int]]:
        """把 grid_size×grid_size 的网格按 window_size×window_size 切成若干 chunk。
        返回每个 chunk 包含的 patch 序号列表（0-indexed，对应 token 序号 1..N-1）。
        """
        chunks = []
        n_win = math.ceil(grid_size / window_size)
        for wr in range(n_win):
            for wc in range(n_win):
                indices = []
                for dr in range(window_size):
                    for dc in range(window_size):
                        r = wr * window_size + dr
                        c = wc * window_size + dc
                        if r < grid_size and c < grid_size:
                            patch_idx = r * grid_size + c  # 0-indexed patch
                            indices.append(patch_idx)
                if indices:
                    chunks.append(indices)
        return chunks

    def forward(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        q: [B, H, N_q, D]
        k: [B, H, N_k, D]   N_k = 1(cls) + grid_size^2

        返回 (mask, scores):
            mask:   [B, H, N_q, N_k] bool
            scores: [B, H, N_q, N_k] float，完整 Q@K 分数（供 Attention 层复用）
        """
        B, H, N_q, D = q.shape
        N_k = k.shape[2]
        device = q.device

        if self.token_budget >= N_k:
            return torch.ones(B, H, N_q, N_k, dtype=torch.bool, device=device), None

        has_cls = self.always_keep_cls  # 假设位置 0 是 cls token
        n_patch = N_k - (1 if has_cls else 0)

        # 如果 chunk 表与实际 patch 数不符（不同分辨率），退化为全选
        if n_patch != self.grid_size ** 2:
            return torch.ones(B, H, N_q, N_k, dtype=torch.bool, device=device), None

        scale = 1.0 / math.sqrt(D)

        # patch 侧的 K（排除 cls token）
        k_patch = k[:, :, 1:, :] if has_cls else k  # [B, H, n_patch, D]
        scores_patch = torch.matmul(q, k_patch.transpose(-2, -1)) * scale  # [B, H, N_q, n_patch]

        num_chunks = len(self._chunk_indices)
        chunk_budget = max(1, math.ceil(self.token_budget / (self.window_size ** 2)))

        # 每个 chunk 的重要性 = chunk 内所有 patch 的最大注意力分数
        chunk_scores = torch.zeros(B, H, N_q, num_chunks, device=device)
        for ci, idxs in enumerate(self._chunk_indices):
            idx_t = torch.tensor(idxs, device=device)
            chunk_scores[:, :, :, ci] = scores_patch[:, :, :, idx_t].max(dim=-1).values

        k_sel = min(chunk_budget, num_chunks)
        _, top_idx = torch.topk(chunk_scores, k=k_sel, dim=-1)  # [B, H, N_q, k_sel]

        # patch 级 mask（不含 cls 列）
        patch_mask = torch.zeros(B, H, N_q, n_patch, dtype=torch.bool, device=device)
        for ci, idxs in enumerate(self._chunk_indices):
            idx_t = torch.tensor(idxs, device=device)
            chunk_sel = (top_idx == ci).any(dim=-1)  # [B, H, N_q]
            patch_mask[:, :, :, idx_t] |= chunk_sel.unsqueeze(-1)

        # 拼回 cls token 列
        if has_cls:
            cls_mask = torch.ones(B, H, N_q, 1, dtype=torch.bool, device=device)
            mask = torch.cat([cls_mask, patch_mask], dim=-1)
            # 补全 cls 列的 scores（供 Attention 层复用完整 Q@K）
            k_cls = k[:, :, 0:1, :]  # [B, H, 1, D]
            scores_cls = torch.matmul(q, k_cls.transpose(-2, -1)) * scale  # [B, H, N_q, 1]
            scores_full = torch.cat([scores_cls, scores_patch], dim=-1)  # [B, H, N_q, N_k]
        else:
            mask = patch_mask
            scores_full = scores_patch

        # 返回 mask 和完整 scores（供 Attention 层复用，避免重复计算 Q@K）
        return mask, scores_full
