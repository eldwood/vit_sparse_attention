"""
vit_sparse_attn — ViT 自适应稀疏注意力（正式版）

将 Twilight 的 Select-then-Prune 架构迁移到 Vision Transformer。
支持 ImageNet-1K 完整参数的 ViT-Base/Large 模型。
"""

from .models.vit_sparse import build_sparse_vit, SparseConfig

__all__ = ["build_sparse_vit", "SparseConfig"]
