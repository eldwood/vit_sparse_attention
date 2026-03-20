"""Pruner 基类"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod


class BasePruner(ABC, nn.Module):
    """
    Pruner 在 Selector 已选出候选 token 的基础上进一步剪枝。

    输入:
        attn_weights: [B, H, N_q, N_k]  已经 masked（未选中位置为 -inf）的注意力分数

    输出:
        mask: [B, H, N_q, N_k]  bool，True 表示最终保留
    """

    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(self, attn_weights: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
