"""
量化 Weight Estimator：参照 Twilight 的 quantize.py。

用 int8 或 int4 量化 K，在 Selector 阶段用低精度估算注意力分数，
减少 Selector 步骤的内存带宽和计算量。
最终注意力计算仍然使用全精度 K。

量化方案：per-channel min-max 线性量化（和 Twilight 保持一致）。
"""

import math
import torch
import torch.nn as nn

from .base_estimator import BaseEstimator


def quantize_int(x: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    对张量 x 做 per-row（最后一维以外的最后一维）min-max 量化。
    实际上对 [*, D] 做 per-D（per-channel）量化。

    返回: (quantized_int, scale, zero_point)  均可用于反量化
    """
    qmin = 0
    qmax = 2 ** bits - 1

    x_min = x.min(dim=-1, keepdim=True).values
    x_max = x.max(dim=-1, keepdim=True).values

    scale = (x_max - x_min).clamp(min=1e-8) / qmax
    zero_point = (-x_min / scale).round().clamp(qmin, qmax)

    x_q = ((x / scale) + zero_point).round().clamp(qmin, qmax)
    return x_q, scale, zero_point


def dequantize_int(
    x_q: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
) -> torch.Tensor:
    return (x_q - zero_point) * scale


class QuantizedEstimator(BaseEstimator):
    """
    用量化 K 估算注意力分数供 Pruner 使用。

    Args:
        bits: 量化精度，支持 4 或 8
    """

    def __init__(self, bits: int = 8):
        super().__init__()
        assert bits in (4, 8), "只支持 4-bit 或 8-bit 量化"
        self.bits = bits

    @torch.no_grad()
    def forward(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """
        q: [B, H, N_q, D]
        k: [B, H, N_k, D]
        返回估计分数: [B, H, N_q, N_k]
        """
        B, H, N_k, D = k.shape

        # 对 K 的最后一维（head_dim D）做量化，保持形状
        k_flat = k.reshape(-1, D)
        k_q, scale, zp = quantize_int(k_flat, self.bits)
        k_deq = dequantize_int(k_q, scale, zp).reshape(B, H, N_k, D)

        scale_factor = 1.0 / math.sqrt(D)
        est_scores = torch.matmul(q, k_deq.transpose(-2, -1)) * scale_factor
        return est_scores
