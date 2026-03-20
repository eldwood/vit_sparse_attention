"""
build_sparse_vit：从 timm 预训练 ViT 构建稀疏注意力版本（正式版）

策略：
  1. 用 timm.create_model 加载完整参数（ImageNet-1K 预训练权重）
  2. 遍历所有 Transformer Block 的 Attention 层
  3. 创建 ViTSparseAttention 实例，并从原始 Attention 层迁移全部参数
     （qkv.weight/bias, proj.weight/bias）
  4. 返回修改后的模型

支持的 timm 模型名（均有公开 ImageNet-1K 权重）：
  - vit_base_patch16_224        (ViT-B/16,  86M params)
  - vit_large_patch16_224       (ViT-L/16, 307M params)
  - vit_small_patch16_224       (ViT-S/16,  22M params)
  - vit_base_patch32_224        (ViT-B/32,  88M params)
"""

import timm
import torch
import torch.nn as nn
from dataclasses import dataclass, field
from typing import Optional

import timm.models.vision_transformer as vit_module

from ..attention import ViTSparseAttention
from ..selectors.quest_selector import QuestSelector
from ..selectors.spatial_quest_selector import SpatialQuestSelector
from ..selectors.topk_selector import TopKSelector
from ..pruners.top_p_pruner import TopPPruner
from ..pruners.threshold_pruner import ThresholdPruner
from ..estimators.quantized_estimator import QuantizedEstimator
from ..utils.budget_tracker import BudgetTracker
from ..utils.latency_tracker import LatencyTracker


@dataclass
class SparseConfig:
    """
    稀疏注意力超参数配置。

    selector:       'quest' | 'spatial_quest' | 'topk' | 'none'
    token_budget:   Selector 阶段每个 query 最多关注的 key 数
    chunk_size:     Quest Selector 的 1D chunk 大小（仅 selector='quest'）
    grid_size:      图像 patch 网格边长（仅 selector='spatial_quest'）
    window_size:    2D 窗口边长（仅 selector='spatial_quest'）
    pruner:         'top_p' | 'threshold' | 'none'
    top_p_threshold: Top-p 阈值（仅 pruner='top_p'）
    min_tokens:     每个 query 至少保留的 token 数
    estimator:      'quantized' | 'none'（Estimator 供 Pruner 使用）
    quant_bits:     量化精度（仅 estimator='quantized'）
    track_budget:   是否启用 BudgetTracker（评估时使用，推理时关闭以节省开销）
    use_estimator_for_output: 为 True 且 estimator 存在时，跳过完整 Q@K，
        直接用 estimator 估算分数做最终注意力（省一次 N² matmul，略有精度损失）
    """

    selector: str = "quest"
    token_budget: int = 128
    chunk_size: int = 16
    grid_size: int = 14
    window_size: int = 4
    pruner: str = "top_p"
    top_p_threshold: float = 0.9
    min_tokens: int = 1
    estimator: str = "none"
    quant_bits: int = 8
    track_budget: bool = False
    use_estimator_for_output: bool = False
    track_latency: bool = False   # 是否启用组件级延迟追踪（benchmark 时开启）


def _build_selector(cfg: SparseConfig):
    if cfg.selector == "quest":
        return QuestSelector(
            token_budget=cfg.token_budget,
            chunk_size=cfg.chunk_size,
        )
    elif cfg.selector == "spatial_quest":
        return SpatialQuestSelector(
            token_budget=cfg.token_budget,
            grid_size=cfg.grid_size,
            window_size=cfg.window_size,
        )
    elif cfg.selector == "topk":
        return TopKSelector(token_budget=cfg.token_budget)
    elif cfg.selector == "none":
        return None
    else:
        raise ValueError(f"未知 selector: {cfg.selector}")


def _build_pruner(cfg: SparseConfig):
    if cfg.pruner == "top_p":
        return TopPPruner(threshold=cfg.top_p_threshold, min_tokens=cfg.min_tokens)
    elif cfg.pruner == "threshold":
        return ThresholdPruner(min_tokens=cfg.min_tokens)
    elif cfg.pruner == "none":
        return None
    else:
        raise ValueError(f"未知 pruner: {cfg.pruner}")


def _build_estimator(cfg: SparseConfig):
    if cfg.estimator == "quantized":
        return QuantizedEstimator(bits=cfg.quant_bits)
    elif cfg.estimator == "none":
        return None
    else:
        raise ValueError(f"未知 estimator: {cfg.estimator}")


def _replace_attention_layer(
    orig_attn: vit_module.Attention,
    cfg: SparseConfig,
    layer_name: str,
) -> ViTSparseAttention:
    """
    创建 ViTSparseAttention 并从原始 Attention 层迁移权重。
    """
    dim = orig_attn.qkv.in_features
    num_heads = orig_attn.num_heads
    has_bias = orig_attn.qkv.bias is not None

    tracker = BudgetTracker(layer_name) if cfg.track_budget else None
    lat_tracker = LatencyTracker(layer_name) if cfg.track_latency else None

    sparse_attn = ViTSparseAttention(
        dim=dim,
        num_heads=num_heads,
        qkv_bias=has_bias,
        attn_drop=orig_attn.attn_drop.p if hasattr(orig_attn, "attn_drop") else 0.0,
        proj_drop=orig_attn.proj_drop.p if hasattr(orig_attn, "proj_drop") else 0.0,
        selector=_build_selector(cfg),
        pruner=_build_pruner(cfg),
        estimator=_build_estimator(cfg),
        budget_tracker=tracker,
        latency_tracker=lat_tracker,
    )

    # 迁移权重
    with torch.no_grad():
        sparse_attn.qkv.weight.copy_(orig_attn.qkv.weight)
        if has_bias:
            sparse_attn.qkv.bias.copy_(orig_attn.qkv.bias)
        sparse_attn.proj.weight.copy_(orig_attn.proj.weight)
        if orig_attn.proj.bias is not None:
            sparse_attn.proj.bias.copy_(orig_attn.proj.bias)

    return sparse_attn


def build_sparse_vit(
    model_name: str = "vit_base_patch16_224",
    pretrained: bool = True,
    sparse_cfg: Optional[SparseConfig] = None,
    num_classes: int = 1000,
) -> nn.Module:
    """
    加载 timm 预训练 ViT，将所有 Attention 层替换为 ViTSparseAttention。

    Args:
        model_name:  timm 模型名称
        pretrained:  是否加载 ImageNet-1K 预训练权重
        sparse_cfg:  SparseConfig 实例；为 None 时仅加载标准模型（不替换）
        num_classes: 分类数（ImageNet-1K = 1000）

    Returns:
        修改后的 ViT 模型，参数全部保留，仅 Attention.forward 逻辑改变
    """
    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
    )

    if sparse_cfg is None:
        print(f"加载标准 {model_name}（不启用稀疏注意力）")
        return model

    replaced = 0
    for name, module in model.named_modules():
        if isinstance(module, vit_module.Attention):
            parent_name, attn_attr = name.rsplit(".", 1) if "." in name else ("", name)
            parent = model if parent_name == "" else dict(model.named_modules())[parent_name]
            new_attn = _replace_attention_layer(module, sparse_cfg, layer_name=name)
            setattr(parent, attn_attr, new_attn)
            replaced += 1

    print(
        f"已替换 {replaced} 个注意力层 | "
        f"selector={sparse_cfg.selector}(budget={sparse_cfg.token_budget}) | "
        f"pruner={sparse_cfg.pruner}(p={sparse_cfg.top_p_threshold}) | "
        f"estimator={sparse_cfg.estimator}"
    )
    return model


def get_budget_trackers(model: nn.Module) -> dict:
    """
    收集模型中所有 ViTSparseAttention 层的 BudgetTracker。

    Returns:
        {layer_name_fragment: BudgetTracker}
    """
    trackers = {}
    for name, module in model.named_modules():
        if isinstance(module, ViTSparseAttention) and module.budget_tracker is not None:
            trackers[name] = module.budget_tracker
    return trackers


def reset_budget_trackers(model: nn.Module):
    """重置所有 BudgetTracker 的统计数据"""
    for module in model.modules():
        if isinstance(module, ViTSparseAttention) and module.budget_tracker is not None:
            module.budget_tracker.reset()


def get_latency_trackers(model: nn.Module) -> dict:
    """
    收集模型中所有 ViTSparseAttention 层的 LatencyTracker。

    Returns:
        {layer_name: LatencyTracker}
    """
    trackers = {}
    for name, module in model.named_modules():
        if isinstance(module, ViTSparseAttention) and module.latency_tracker is not None:
            trackers[name] = module.latency_tracker
    return trackers


def reset_latency_trackers(model: nn.Module):
    """重置所有 LatencyTracker 的统计数据"""
    for module in model.modules():
        if isinstance(module, ViTSparseAttention) and module.latency_tracker is not None:
            module.latency_tracker.reset()
