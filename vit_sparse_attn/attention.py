"""
ViT 稀疏注意力核心模块（正式版）

实现 Select-then-Prune 流程：
    1. Selector  → 粗筛候选 token（只返回 mask，不计算完整 Q@K）
    2. Estimator → （可选）用低精度 K 在 mask 范围内估算注意力分数，供 Pruner 使用
    3. Pruner    → 在候选中精细剪枝（Top-p 自适应）
    4. 最终注意力 → 只对留存 token 计算 softmax + weighted sum

流程说明：
    - 有 Estimator：用量化 K 估算分数（masked_fill select_mask）→ Pruner → 最终 Q@K
    - 无 Estimator：直接计算完整 Q@K（masked_fill select_mask）→ Pruner → 复用分数
    - 无 Pruner：selector mask 直接用于最终注意力
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .selectors.base_selector import BaseSelector
from .pruners.base_pruner import BasePruner
from .estimators.base_estimator import BaseEstimator
from .utils.budget_tracker import BudgetTracker
from .utils.latency_tracker import LatencyTracker, CudaTimer


class ViTSparseAttention(nn.Module):
    """
    标准 ViT 多头注意力 + Select-then-Prune 稀疏机制。

    参数设计与 timm 的 Attention 层保持兼容，方便权重迁移：
        dim, num_heads, qkv_bias, attn_drop, proj_drop

    额外参数（稀疏组件）：
        selector:        BaseSelector 实例，为 None 时等价于全注意力
        pruner:          BasePruner 实例，为 None 时不做二次剪枝
        estimator:       BaseEstimator 实例，为 None 时 Pruner 使用全精度 QK 分数
        budget_tracker:  BudgetTracker 实例，用于统计实际保留 token 比例
        latency_tracker: LatencyTracker 实例，为 None 时不计时
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        selector: Optional[BaseSelector] = None,
        pruner: Optional[BasePruner] = None,
        estimator: Optional[BaseEstimator] = None,
        budget_tracker: Optional[BudgetTracker] = None,
        latency_tracker: Optional[LatencyTracker] = None,
    ):
        super().__init__()
        assert dim % num_heads == 0, "dim 必须整除 num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.selector = selector
        self.pruner = pruner
        self.estimator = estimator
        self.budget_tracker = budget_tracker
        self.latency_tracker = latency_tracker

    def forward(self, x: torch.Tensor, attn_mask=None) -> torch.Tensor:
        """
        x: [B, N, C]
        attn_mask: timm Block 会传入，本实现中未使用（ViT 分类无因果 mask）
        返回: [B, N, C]
        """
        B, N, C = x.shape
        H = self.num_heads
        lt = self.latency_tracker          # 简写，None 时计时块自动跳过
        device = x.device

        def timer(component: str):
            """返回计时上下文管理器；lt 为 None 时返回空 no-op。"""
            if lt is not None:
                return CudaTimer(lt, component, device)
            return _NoOpCtx()

        # ── QKV 投影 ──
        with timer("qkv_proj"):
            qkv = self.qkv(x)                               # [B, N, 3C]
            qkv = qkv.reshape(B, N, 3, H, self.head_dim)   # [B, N, 3, H, D]
            qkv = qkv.permute(2, 0, 3, 1, 4)               # [3, B, H, N, D]
            q, k, v = qkv.unbind(0)                         # [B, H, N, D]

        # ── Step 1: Selector（粗筛，只返回 mask） ──
        with timer("selector"):
            if self.selector is not None:
                select_mask, _ = self.selector(q, k)        # [B, H, N, N] bool
            else:
                select_mask = None

        # ── Step 2 & 3: Estimator + Pruner ──
        if self.pruner is not None:
            if self.estimator is not None:
                with timer("estimator"):
                    est_scores = self.estimator(q, k)
                    if select_mask is not None:
                        est_scores = est_scores.masked_fill(~select_mask, float("-inf"))
                with timer("pruner"):
                    prune_mask = self.pruner(est_scores)
                with timer("full_attn"):
                    attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
                    attn = attn.masked_fill(~prune_mask, float("-inf"))
            else:
                with timer("full_attn"):
                    attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
                    if select_mask is not None:
                        attn = attn.masked_fill(~select_mask, float("-inf"))
                with timer("pruner"):
                    prune_mask = self.pruner(attn)
                    attn = attn.masked_fill(~prune_mask, float("-inf"))
        else:
            with timer("full_attn"):
                attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
                if select_mask is not None:
                    attn = attn.masked_fill(~select_mask, float("-inf"))

        # 统计实际 token 保留量
        if self.pruner is not None and self.budget_tracker is not None:
            with torch.no_grad():
                kept = prune_mask.float().sum(dim=-1).mean().item()
                self.budget_tracker.update(kept, N)

        # ── Step 4: Softmax + 加权求和 ──
        with timer("proj_out"):
            attn = F.softmax(attn, dim=-1)
            attn = self.attn_drop(attn)
            out = torch.matmul(attn, v)                     # [B, H, N, D]
            out = out.transpose(1, 2).reshape(B, N, C)      # [B, N, C]
            out = self.proj(out)
            out = self.proj_drop(out)

        return out

    def extra_repr(self) -> str:
        return (
            f"num_heads={self.num_heads}, head_dim={self.head_dim}, "
            f"selector={type(self.selector).__name__ if self.selector else 'None'}, "
            f"pruner={type(self.pruner).__name__ if self.pruner else 'None'}, "
            f"estimator={type(self.estimator).__name__ if self.estimator else 'None'}"
        )


class _NoOpCtx:
    """空上下文管理器，latency_tracker 为 None 时使用，零开销。"""
    def __enter__(self): return self
    def __exit__(self, *a): pass
