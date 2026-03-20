"""Weight Estimator 基类"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod


class BaseEstimator(ABC, nn.Module):
    """
    Weight Estimator 用低精度或近似 K 来估算注意力分数，
    供 Pruner 使用（而非 Selector），减少精确 QK 矩阵的计算量。

    输入:
        q: [B, H, N_q, D]  全精度 query
        k: [B, H, N_k, D]  全精度 key（Estimator 内部可能对其量化）

    输出:
        est_scores: [B, H, N_q, N_k]  估计的注意力分数（非归一化）
    """

    @abstractmethod
    def forward(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
