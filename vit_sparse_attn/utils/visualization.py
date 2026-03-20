"""
注意力 mask 可视化工具

用于论文插图：展示稀疏注意力选中的 patch 分布，
帮助解释空间感知 Selector 的工作原理。
"""

import math
from typing import Optional

import torch
import matplotlib
matplotlib.use("Agg")  # 无头环境（服务器）
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


def visualize_attention_mask(
    mask: torch.Tensor,
    grid_size: int = 14,
    head: int = 0,
    query_idx: int = 0,
    save_path: Optional[str] = None,
    title: str = "Sparse Attention Mask",
) -> plt.Figure:
    """
    将单个 head、单个 query 的注意力 mask 可视化为 patch 网格热力图。

    Args:
        mask:       [B, H, N_q, N_k] bool tensor（或 float）
        grid_size:  patch 网格边长（默认 14，对应 ViT-Base/16 + 224×224）
        head:       要可视化的注意力头编号
        query_idx:  要可视化的 query token 序号（0=cls token, 1..N=patch tokens）
        save_path:  若给定，保存到此路径
        title:      图标题

    Returns:
        matplotlib Figure 对象
    """
    mask_np = mask[0, head, query_idx].float().cpu().numpy()  # [N_k]

    # cls token 单独处理（位置 0），剩余 N-1 个 patch 排列成网格
    has_cls = mask_np.shape[0] == grid_size ** 2 + 1
    if has_cls:
        cls_val = mask_np[0]
        patch_vals = mask_np[1:].reshape(grid_size, grid_size)
    else:
        cls_val = None
        patch_vals = mask_np.reshape(grid_size, grid_size)

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    im = ax.imshow(patch_vals, cmap="YlOrRd", vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(title, fontsize=12)
    ax.set_xlabel(f"Patch column (head={head}, query={query_idx})")
    ax.set_ylabel("Patch row")

    if has_cls and cls_val is not None:
        ax.set_title(
            f"{title}\ncls token: {'selected' if cls_val > 0.5 else 'dropped'}",
            fontsize=11,
        )

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def visualize_kept_ratio_per_layer(
    trackers: dict,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    绘制各层平均 token 保留比例的条形图。

    Args:
        trackers: {layer_name: BudgetTracker} dict
        save_path: 若给定，保存到此路径
    """
    names = list(trackers.keys())
    ratios = [t.avg_ratio * 100 for t in trackers.values()]

    fig, ax = plt.subplots(figsize=(max(8, len(names) // 2), 4))
    bars = ax.bar(range(len(names)), ratios, color="steelblue", edgecolor="white")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Token Retention Ratio (%)")
    ax.set_title("Per-layer Token Retention (Top-p Pruner)")
    ax.axhline(100, linestyle="--", color="gray", linewidth=0.8, label="Full attention")
    ax.set_ylim(0, 110)
    ax.legend()

    for bar, ratio in zip(bars, ratios):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{ratio:.0f}%",
            ha="center",
            va="bottom",
            fontsize=7,
        )

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
