"""
评估指标工具函数
"""

import torch
from typing import Tuple


@torch.no_grad()
def accuracy(output: torch.Tensor, target: torch.Tensor, topk: Tuple[int, ...] = (1, 5)):
    """
    计算 top-k 准确率。

    Args:
        output: [B, num_classes] logits
        target: [B] 真实标签
        topk:   需要计算的 top-k 列表

    Returns:
        list of float，与 topk 对应的准确率（百分比）
    """
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)  # [B, maxk]
    pred = pred.t()                                                  # [maxk, B]
    correct = pred.eq(target.unsqueeze(0).expand_as(pred))          # [maxk, B]

    results = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        results.append(correct_k.mul_(100.0 / batch_size).item())
    return results


def compute_flops_ratio(n_kept: float, n_total: int) -> float:
    """
    估算注意力 FLOPs 节省比例。

    标准注意力 FLOPs ∝ N²（QK^T 矩阵乘法）。
    稀疏注意力 FLOPs ∝ N × n_kept（每个 query 只对 n_kept 个 key 做乘法）。

    ratio < 1 意味着节省 FLOPs。
    """
    return n_kept / n_total


class AverageMeter:
    """滑动平均计数器，用于 epoch 内统计 loss/acc"""

    def __init__(self, name: str = ""):
        self.name = name
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        return f"{self.name}: {self.avg:.4f}"
