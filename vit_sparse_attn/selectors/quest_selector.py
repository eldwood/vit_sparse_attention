"""
Quest Selector 的 ViT 版本。

直接复用 Twilight 的 quest_selector 核心逻辑，适配 ViT 的接口：
  - 去掉 model 参数依赖，改用 self.token_budget / self.chunk_size
  - 支持 always_keep_cls（始终保留 cls token，位置 0）
  - 只返回 (mask, None)，不计算完整 Q@K

参考：
  Twilight-main/twilight/pyimpl/quest.py :: quest_selector
"""

import math
import torch

from .base_selector import BaseSelector


class QuestSelector(BaseSelector):
    """
    把 K 侧 token 切成等长 chunk，用 sign(Q) 绝对值最大法估计每个 chunk
    对每个 query 的重要性，选出 top-k_chunk 个 chunk，对应 K 位置标记为选中。

    核心逻辑与 Twilight quest_selector 完全一致：
        sign = (Q > 0) * 1 + (Q <= 0) * -1
        positive_Q = Q * sign
        max_key    = K * sign  （将 K 变换到与 Q 同符号空间）
        chunk_max_key = max_key 按 chunk 分块后取最大值
        estimated_weight = positive_Q @ chunk_max_key.T

    Args:
        token_budget:    每个 query 最多关注多少个 key token
        chunk_size:      每个 chunk 的 token 数
        always_keep_cls: 是否始终保留位置 0（cls token）
    """

    def __init__(
        self,
        token_budget: int,
        chunk_size: int = 16,
        always_keep_cls: bool = True,
    ):
        super().__init__()
        self.token_budget = token_budget
        self.chunk_size = chunk_size
        self.always_keep_cls = always_keep_cls

    def forward(self, q: torch.Tensor, k: torch.Tensor):
        """
        q: [B, H, N_q, D]
        k: [B, H, N_k, D]
        返回 (mask, None):
            mask: [B, H, N_q, N_k] bool
        """
        B, H, N_q, D = q.shape
        N_k = k.shape[2]

        # 如果 budget >= N_k，直接全选
        if self.token_budget >= N_k:
            return torch.ones(B, H, N_q, N_k, dtype=torch.bool, device=q.device), None

        # ── Twilight quest_selector 核心逻辑 ──
        # sign: +1（Q > 0）或 -1（Q <= 0），shape [B, H, N_q, D]
        sign = (q > 0).to(q.dtype) * 2 - 1          # 等价于 (q>0)*1 + (~(q>0))*-1
        positive_q = q * sign                        # 变换后 Q 全为非负
        max_key = k * sign                           # K 做相同符号变换，shape [B, H, N_k, D]

        seq_length = N_k

        # 填充使 seq_length 整除 chunk_size（填充值为 dtype 最小值，不会被选中）
        padding_length = self.chunk_size - (seq_length % self.chunk_size)
        if padding_length < self.chunk_size:
            max_key = torch.cat(
                [
                    max_key,
                    torch.ones(
                        (B, H, padding_length, D),
                        device=max_key.device,
                        dtype=max_key.dtype,
                    ) * torch.finfo(max_key.dtype).min,
                ],
                dim=-2,
            )

        # 分块后取每个 chunk 各维度最大值作为代表向量
        # max_key: [B, H, N_k_pad, D] -> chunk_max_key: [B, H, num_chunks, D]
        N_k_pad = max_key.shape[-2]
        num_chunks = N_k_pad // self.chunk_size
        chunk_max_key = max_key.reshape(
            B, H, num_chunks, self.chunk_size, D
        ).amax(dim=-2)

        # 类型对齐
        if chunk_max_key.dtype == torch.float32:
            positive_q = positive_q.float()

        # estimated_weight: [B, H, N_q, num_chunks]
        estimated_weight = torch.matmul(
            positive_q,
            chunk_max_key.transpose(-2, -1),
        )

        # token_budget -> chunk_budget
        chunk_budget = max(1, self.token_budget // self.chunk_size)
        if self.token_budget % self.chunk_size != 0:
            chunk_budget += 1
        _chunk_budget = min(chunk_budget, num_chunks)

        # TopK chunk 索引: [B, H, N_q, _chunk_budget]
        _, topk = estimated_weight.topk(k=_chunk_budget, dim=-1)

        # chunk 索引 -> token 索引: [B, H, N_q, _chunk_budget * chunk_size]
        topk_tokens = (
            topk.unsqueeze(-1).expand(-1, -1, -1, -1, self.chunk_size)
            * self.chunk_size
            + torch.arange(self.chunk_size, device=q.device)
        ).reshape(B, H, N_q, -1)

        # 生成 mask（用填充后的长度避免越界），再截回原始长度
        mask = torch.zeros(B, H, N_q, N_k_pad, dtype=torch.bool, device=q.device)
        mask.scatter_(dim=-1, index=topk_tokens, value=True)
        mask = mask[:, :, :, :seq_length]

        # cls token（位置 0）始终保留
        if self.always_keep_cls and N_k > 0:
            mask[:, :, :, 0] = True

        return mask, None
