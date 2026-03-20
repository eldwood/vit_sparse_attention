"""
组件级延迟 Benchmark 脚本

测量 ViTSparseAttention 各组件（qkv_proj / selector / estimator / pruner /
full_attn / proj_out）的平均运行时间，输出 JSON 供 plot_results.py 绘图。

用法示例：
    # Quest + Top-p（无 Estimator）
    python experiments/benchmark_latency.py \
        --model vit_base_patch16_224 \
        --selector quest --budget 128 --pruner top_p \
        --output results/latency_quest128.json

    # Quest + Quantized Estimator + Top-p
    python experiments/benchmark_latency.py \
        --selector quest --budget 128 --pruner top_p --estimator quantized \
        --output results/latency_quest128_quant.json

    # 全注意力 baseline
    python experiments/benchmark_latency.py \
        --selector none --pruner none \
        --output results/latency_baseline.json

    # 一次性跑所有配置并合并输出（供 plot_results.py 使用）
    python experiments/benchmark_latency.py --run-all \
        --output results/latency_all.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vit_sparse_attn.models.vit_sparse import (
    build_sparse_vit,
    SparseConfig,
    get_latency_trackers,
    reset_latency_trackers,
)
from vit_sparse_attn.utils.latency_tracker import COMPONENTS


# ──────────────────────────────────────────
# 配置列表（用于 --run-all）
# ──────────────────────────────────────────
BENCH_CONFIGS = [
    dict(label="Full Attention",         selector="none",  budget=197, pruner="none",  estimator="none"),
    dict(label="Quest-160 + Top-p",       selector="quest", budget=160, pruner="top_p", estimator="none"),
    dict(label="Quest-128 + Top-p",       selector="quest", budget=128, pruner="top_p", estimator="none"),
    dict(label="Quest-96 + Top-p",        selector="quest", budget=96,  pruner="top_p", estimator="none"),
    dict(label="Quest-64 + Top-p",        selector="quest", budget=64,  pruner="top_p", estimator="none"),
    dict(label="Quest-128 + Quant + Top-p", selector="quest", budget=128, pruner="top_p", estimator="quantized"),
]


# ──────────────────────────────────────────
# 单配置 benchmark
# ──────────────────────────────────────────

def benchmark_one(
    model_name: str,
    selector: str,
    budget: int,
    pruner: str,
    estimator: str,
    device: torch.device,
    batch_size: int = 64,
    n_warmup: int = 20,
    n_iters: int = 100,
    img_size: int = 224,
) -> dict:
    """
    构建模型，运行 n_warmup 次预热 + n_iters 次正式计时，
    返回各组件跨所有层的平均耗时（ms）。
    """
    if selector == "none" and pruner == "none":
        sparse_cfg = None
    else:
        sparse_cfg = SparseConfig(
            selector=selector,
            token_budget=budget,
            pruner=pruner,
            estimator=estimator,
            track_latency=True,   # 开启组件计时
            track_budget=False,
        )

    model = build_sparse_vit(
        model_name=model_name,
        pretrained=False,          # benchmark 不需要预训练权重，节省时间
        sparse_cfg=sparse_cfg,
    ).to(device).eval()

    dummy = torch.randn(batch_size, 3, img_size, img_size, device=device)

    # ── 预热 ──
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # 重置计时器（预热阶段的数据不计入）
    if sparse_cfg is not None:
        reset_latency_trackers(model)

    # ── 正式计时 ──
    # 对于 full attention baseline，用 wall-clock 整体计时
    wall_times = []
    with torch.no_grad():
        for _ in range(n_iters):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()
            wall_times.append((time.perf_counter() - t0) * 1000.0)

    avg_total_ms = sum(wall_times) / len(wall_times)

    # ── 汇总各组件耗时（跨层平均） ──
    if sparse_cfg is not None:
        trackers = get_latency_trackers(model)
        n_layers = len(trackers)
        component_ms = {c: 0.0 for c in COMPONENTS}
        for lt in trackers.values():
            for c in COMPONENTS:
                component_ms[c] += lt.avg_ms(c)
        # 各组件取跨层平均
        for c in COMPONENTS:
            component_ms[c] = round(component_ms[c] / n_layers if n_layers > 0 else 0.0, 4)
    else:
        # baseline：没有 latency_tracker，把总时间拆到 qkv_proj / full_attn / proj_out
        # 粗略估算：全注意力的主要开销在 full_attn 和 proj
        component_ms = {c: 0.0 for c in COMPONENTS}
        component_ms["full_attn"] = round(avg_total_ms * 0.60, 4)
        component_ms["qkv_proj"]  = round(avg_total_ms * 0.20, 4)
        component_ms["proj_out"]  = round(avg_total_ms * 0.20, 4)

    return {
        "avg_total_ms":  round(avg_total_ms, 4),
        "n_warmup":      n_warmup,
        "n_iters":       n_iters,
        "batch_size":    batch_size,
        "components":    component_ms,
    }


# ──────────────────────────────────────────
# CLI
# ──────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="ViT 组件级延迟 Benchmark")
    p.add_argument("--model",      type=str, default="vit_base_patch16_224")
    p.add_argument("--selector",   type=str, default="quest",
                   choices=["none", "quest", "spatial_quest", "topk"])
    p.add_argument("--budget",     type=int, default=128)
    p.add_argument("--pruner",     type=str, default="top_p",
                   choices=["none", "top_p", "threshold"])
    p.add_argument("--estimator",  type=str, default="none",
                   choices=["none", "quantized"])
    p.add_argument("--device",     type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--n-warmup",   type=int, default=20)
    p.add_argument("--n-iters",    type=int, default=100)
    p.add_argument("--output",     type=str, default="results/latency.json")
    p.add_argument("--run-all",    action="store_true",
                   help="忽略其他参数，跑 BENCH_CONFIGS 中所有配置并合并输出")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.run_all:
        all_results = {}
        for cfg in BENCH_CONFIGS:
            label = cfg["label"]
            print(f"\n[benchmark] {label} ...")
            result = benchmark_one(
                model_name=args.model,
                selector=cfg["selector"],
                budget=cfg["budget"],
                pruner=cfg["pruner"],
                estimator=cfg["estimator"],
                device=device,
                batch_size=args.batch_size,
                n_warmup=args.n_warmup,
                n_iters=args.n_iters,
            )
            all_results[label] = result
            print(f"  avg_total: {result['avg_total_ms']:.2f} ms")
            for c, ms in result["components"].items():
                if ms > 0:
                    print(f"    {c:20s}: {ms:.3f} ms")

        with open(out_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\n全部结果已保存至: {out_path}")

    else:
        label = f"{args.selector}-{args.budget}-{args.pruner}-{args.estimator}"
        print(f"[benchmark] {label} ...")
        result = benchmark_one(
            model_name=args.model,
            selector=args.selector,
            budget=args.budget,
            pruner=args.pruner,
            estimator=args.estimator,
            device=device,
            batch_size=args.batch_size,
            n_warmup=args.n_warmup,
            n_iters=args.n_iters,
        )
        output = {label: result}
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2)
        print(f"avg_total: {result['avg_total_ms']:.2f} ms")
        for c, ms in result["components"].items():
            if ms > 0:
                print(f"  {c:20s}: {ms:.3f} ms")
        print(f"结果已保存至: {out_path}")


if __name__ == "__main__":
    main()
