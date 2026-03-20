"""
Top-p Pruner：Twilight 核心组件，直接迁移到 ViT。

原理：对每个 query，将候选 token 的注意力概率从大到小排列，
取累积概率恰好超过阈值 p 的最小前缀集合。
自适应性：注意力集中的 query（如 cls token）只需极少 token 即可达到 p=0.9，
注意力分散的 query 则保留更多 token。
"""

import torch

from .base_pruner import BasePruner


class TopPPruner(BasePruner):
    """
    Args:
        threshold: 累积概率阈值 p，范围 (0, 1]，越大保留越多，1.0 = 不剪枝
        min_tokens: 每个 query 至少保留的 token 数（防止过度剪枝）
    """

    def __init__(self, threshold: float = 0.9, min_tokens: int = 1):
        super().__init__()
        self.threshold = threshold
        self.min_tokens = min_tokens

    def forward(self, attn_weights: torch.Tensor) -> torch.Tensor:
        """
        attn_weights: [B, H, N_q, N_k]（未选中位置已填 -inf）
        返回 mask: [B, H, N_q, N_k] bool
        """
        # softmax 归一化（-inf 位置概率趋向 0）
        probs = torch.softmax(attn_weights, dim=-1)

        # 按概率降序排列
        sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)

        # 累积概率
        cumsum = torch.cumsum(sorted_probs, dim=-1)

        # 保留累积概率 <= threshold 的前缀（至少保留 min_tokens 个）
        keep = cumsum - sorted_probs < self.threshold  # 严格意义：选入后 cumsum 首次超过 threshold
        # 保证每行至少有 min_tokens 个 True
        keep[:, :, :, : self.min_tokens] = True

        # 将排序后的 keep 还原到原始 token 顺序
        mask = torch.zeros_like(probs, dtype=torch.bool)
        mask.scatter_(-1, sorted_idx, keep)

        return mask
