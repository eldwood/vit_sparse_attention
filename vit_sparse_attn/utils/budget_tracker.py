"""
BudgetTracker：统计每层实际保留 token 的平均数量和比例。

类比 Twilight 的 HistoryBudgetInfo，用于：
  - 监控不同层的稀疏度是否合理
  - 实验分析：不同阈值下的自适应预算分布
  - 可视化：各层保留比例热力图
"""


class BudgetTracker:
    """
    线程不安全（仅单进程使用），eval 结束后调用 summary() 打印报告。
    """

    def __init__(self, layer_name: str = ""):
        self.layer_name = layer_name
        self.reset()

    def reset(self):
        self._total_kept = 0.0
        self._total_n = 0
        self._calls = 0

    def update(self, avg_kept: float, n_tokens: int):
        """
        avg_kept: 当前 batch 每个 query 平均保留的 key token 数
        n_tokens: 总 token 数 N
        """
        self._total_kept += avg_kept
        self._total_n += n_tokens
        self._calls += 1

    @property
    def avg_kept(self) -> float:
        return self._total_kept / self._calls if self._calls > 0 else 0.0

    @property
    def avg_ratio(self) -> float:
        """平均保留比例 = avg_kept / N"""
        if self._calls == 0 or self._total_n == 0:
            return 0.0
        return (self._total_kept / self._calls) / (self._total_n / self._calls)

    def summary(self) -> str:
        return (
            f"[{self.layer_name}] "
            f"avg_kept={self.avg_kept:.1f} tokens, "
            f"ratio={self.avg_ratio * 100:.1f}%, "
            f"calls={self._calls}"
        )

    def __repr__(self) -> str:
        return self.summary()
