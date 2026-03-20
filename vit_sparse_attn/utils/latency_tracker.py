"""组件级延迟追踪工具。

每个 ViTSparseAttention 层持有一个 LatencyTracker 实例，
记录 selector / estimator / pruner / full_attn 各阶段的累计耗时和调用次数，
供 benchmark_latency.py 汇总后绘图。
"""

import time
from dataclasses import dataclass, field
from typing import Dict

import torch


COMPONENTS = ["qkv_proj", "selector", "estimator", "pruner", "full_attn", "proj_out"]


class LatencyTracker:
    """追踪单个 Attention 层各组件的耗时（毫秒）。"""

    def __init__(self, layer_name: str):
        self.layer_name = layer_name
        self._total_ms: Dict[str, float] = {c: 0.0 for c in COMPONENTS}
        self._count: Dict[str, int] = {c: 0 for c in COMPONENTS}

    def reset(self):
        for c in COMPONENTS:
            self._total_ms[c] = 0.0
            self._count[c] = 0

    def record(self, component: str, elapsed_ms: float):
        """记录一次组件调用耗时（ms）。"""
        if component not in self._total_ms:
            self._total_ms[component] = 0.0
            self._count[component] = 0
        self._total_ms[component] += elapsed_ms
        self._count[component] += 1

    def avg_ms(self, component: str) -> float:
        """返回某组件的平均耗时（ms），若未记录则返回 0。"""
        n = self._count.get(component, 0)
        return self._total_ms.get(component, 0.0) / n if n > 0 else 0.0

    def summary(self) -> Dict[str, float]:
        """返回各组件的平均耗时字典 {component: avg_ms}。"""
        return {c: self.avg_ms(c) for c in COMPONENTS}


class CudaTimer:
    """
    上下文管理器：精确测量 CUDA 操作耗时（ms）。
    在 CPU 模式下退化为 time.perf_counter。

    用法：
        with CudaTimer(tracker, "selector", device):
            ... # 被测代码
    """

    def __init__(self, tracker: LatencyTracker, component: str, device: torch.device):
        self.tracker = tracker
        self.component = component
        self.use_cuda = device.type == "cuda"
        self._start_event = None
        self._end_event = None
        self._t0 = None

    def __enter__(self):
        if self.use_cuda:
            self._start_event = torch.cuda.Event(enable_timing=True)
            self._end_event = torch.cuda.Event(enable_timing=True)
            self._start_event.record()
        else:
            self._t0 = time.perf_counter()
        return self

    def __exit__(self, *args):
        if self.use_cuda:
            self._end_event.record()
            torch.cuda.synchronize()
            elapsed = self._start_event.elapsed_time(self._end_event)  # ms
        else:
            elapsed = (time.perf_counter() - self._t0) * 1000.0
        self.tracker.record(self.component, elapsed)
