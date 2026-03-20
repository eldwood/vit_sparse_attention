"""Selector 基类：定义接口契约"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Optional, Tuple


class BaseSelector(ABC, nn.Module):
    """
    Selector 从 N 个 key token 中为每个 query token 选出候选子集。

    输入:
        q: [B, H, N_q, D]
        k: [B, H, N_k, D]

    输出:
        mask:   [B, H, N_q, N_k]  bool，True 表示该 key 被选中参与后续计算
        scores: [B, H, N_q, N_k]  float，Q@K 未经 softmax 的原始分数（可复用，避免重复计算）
                若 Selector 内部未计算完整 QK 分数，则返回 None
    """

    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        raise NotImplementedError
