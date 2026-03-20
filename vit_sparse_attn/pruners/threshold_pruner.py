"""
Threshold Pruner：基于固定概率阈值的逐元素剪枝（消融用）。

与 Top-p 的区别：Top-p 保留累积概率前缀，Threshold 保留单个 token 概率
超过固定阈值的所有 token（预算不自适应）。
"""

import torch

from .base_pruner import BasePruner


class ThresholdPruner(BasePruner):
    """
    Args:
        threshold: 单个 token 概率阈值，低于此值的 token 被剪除
        min_tokens: 每行至少保留的 token 数
    """

    def __init__(self, threshold: float = 0.01, min_tokens: int = 1):
        super().__init__()
        self.threshold = threshold
        self.min_tokens = min_tokens

    def forward(self, attn_weights: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(attn_weights, dim=-1)
        mask = probs >= self.threshold

        # 确保每行至少保留 min_tokens：对概率最大的几个强制保留
        if self.min_tokens > 0:
            _, top_idx = torch.topk(probs, k=self.min_tokens, dim=-1)
            mask.scatter_(-1, top_idx, True)

        return mask
