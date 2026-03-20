"""
ImageNet-1K 评估脚本（正式版）

用途：
  1. 加载预训练 ViT（vit_base_patch16_224 等）
  2. 可选地替换为稀疏注意力版本
  3. 在 ImageNet-1K validation set 上评估 Top-1 / Top-5 准确率
  4. 打印各层 token 保留比例（Budget Report）
  5. 支持消融实验：--selector none/quest/spatial_quest/topk + --budget N

使用示例：
  # 基线（全注意力）
  python experiments/eval_imagenet.py --data /path/to/imagenet --model vit_base_patch16_224

  # 稀疏注意力
  python experiments/eval_imagenet.py \
      --data /path/to/imagenet \
      --model vit_base_patch16_224 \
      --selector quest --budget 128 --pruner top_p --threshold 0.9

  # 消融：只看 Selector 不用 Pruner
  python experiments/eval_imagenet.py \
      --data /path/to/imagenet \
      --selector quest --budget 64 --pruner none

ImageNet 目录结构要求（标准 torchvision 格式）：
  /path/to/imagenet/
    train/
      n01440764/  ...
    val/
      n01440764/  ...
"""

import argparse
import csv
import datetime
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as T
import torchvision.datasets as datasets

# 将项目根目录加入 sys.path，确保 vit_sparse_attn 可导入
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vit_sparse_attn.models.vit_sparse import (
    build_sparse_vit,
    SparseConfig,
    get_budget_trackers,
    reset_budget_trackers,
    get_latency_trackers,
    reset_latency_trackers,
)
from vit_sparse_attn.utils.latency_tracker import COMPONENTS
from vit_sparse_attn.utils.metrics import accuracy, AverageMeter
from vit_sparse_attn.utils.visualization import visualize_kept_ratio_per_layer


# ──────────────────────────────────────────
# 数据加载
# ──────────────────────────────────────────

def build_val_loader(data_root: str, batch_size: int, num_workers: int) -> DataLoader:
    val_dir = os.path.join(data_root, "val")
    transform = T.Compose([
        T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dataset = datasets.ImageFolder(val_dir, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    print(f"ImageNet val: {len(dataset)} images, {len(loader)} batches")
    return loader


# ──────────────────────────────────────────
# 评估循环
# ──────────────────────────────────────────

@torch.no_grad()    # 关闭梯度计算，评估时不需要反向传播
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    print_freq: int = 50,
) -> dict:
    model.eval()
    top1 = AverageMeter("Top-1")
    top5 = AverageMeter("Top-5")
    batch_time = AverageMeter("Batch Time")
    n_images = 0

    end = time.time()
    for i, (images, targets) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(images)
        acc1, acc5 = accuracy(outputs, targets, topk=(1, 5))

        n_images += images.size(0)
        top1.update(acc1, images.size(0))
        top5.update(acc5, images.size(0))
        batch_time.update(time.time() - end)
        end = time.time()

        if (i + 1) % print_freq == 0 or (i + 1) == len(loader):
            eta = batch_time.avg * (len(loader) - i - 1)
            print(
                f"[{i+1:4d}/{len(loader)}] "
                f"Top-1: {top1.avg:.2f}%  Top-5: {top5.avg:.2f}%  "
                f"ETA: {eta:.0f}s"
            )

    total_time_s = batch_time.sum
    latency_ms_per_image = (total_time_s / n_images * 1000) if n_images else 0
    throughput_imgs_per_sec = (n_images / total_time_s) if total_time_s > 0 else 0

    return {
        "top1": top1.avg,
        "top5": top5.avg,
        "total_time_s": total_time_s,
        "n_images": n_images,
        "latency_ms_per_image": latency_ms_per_image,
        "throughput_imgs_per_sec": throughput_imgs_per_sec,
    }


# ──────────────────────────────────────────
# 主函数
# ──────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="ViT Sparse Attention — ImageNet-1K Eval")
    p.add_argument("--data", type=str, required=True, help="ImageNet 根目录（含 train/ 和 val/）")
    p.add_argument("--model", type=str, default="vit_base_patch16_224",
                   help="timm 模型名")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # 稀疏注意力选项（不填则使用全注意力 baseline）
    p.add_argument("--selector", type=str, default="none",
                   choices=["none", "quest", "spatial_quest", "topk"],
                   help="Selector 类型")
    p.add_argument("--budget", type=int, default=128,
                   help="Selector token budget（每个 query 最多关注的 key 数）")
    p.add_argument("--chunk-size", type=int, default=16,
                   help="Quest Selector 的 chunk 大小")
    p.add_argument("--grid-size", type=int, default=14,
                   help="SpatialQuest 的 patch 网格边长")
    p.add_argument("--window-size", type=int, default=4,
                   help="SpatialQuest 的 2D 窗口大小")
    p.add_argument("--pruner", type=str, default="top_p",
                   choices=["none", "top_p", "threshold"],
                   help="Pruner 类型")
    p.add_argument("--threshold", type=float, default=0.9,
                   help="Top-p 阈值")
    p.add_argument("--estimator", type=str, default="none",
                   choices=["none", "quantized"],
                   help="Weight Estimator（量化 K）")
    p.add_argument("--quant-bits", type=int, default=8, choices=[4, 8])

    # 输出
    p.add_argument("--save-dir", type=str, default=None,
                   help="保存 budget report 图表的目录")
    p.add_argument("--print-freq", type=int, default=50)
    p.add_argument("--log-file", type=str, default="results/experiment_log.csv",
                   help="实验结果记录文件（CSV），每次运行自动追加一行")
    p.add_argument("--note", type=str, default="",
                   help="本次实验备注，写入日志（如 'quest baseline' 等）")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    # 构建 SparseConfig
    if args.selector == "none" and args.pruner == "none":
        sparse_cfg = None
        print("=== 运行全注意力 baseline ===")
    else:
        sparse_cfg = SparseConfig(
            selector=args.selector,
            token_budget=args.budget,
            chunk_size=args.chunk_size,
            grid_size=args.grid_size,
            window_size=args.window_size,
            pruner=args.pruner,
            top_p_threshold=args.threshold,
            estimator=args.estimator,
            quant_bits=args.quant_bits,
            track_budget=True,   # 评估时开启 tracker
            track_latency=True,  # 同时开启组件级延迟追踪
        )
        print(f"=== 运行稀疏注意力: {sparse_cfg} ===")

    # 构建模型
    print(f"加载模型 {args.model} (pretrained=True) ...")
    model = build_sparse_vit(
        model_name=args.model,
        pretrained=True,
        sparse_cfg=sparse_cfg,
    )
    model = model.to(device)
    model.eval()

    # 多 GPU 支持（可选）
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
        print(f"使用 {torch.cuda.device_count()} 张 GPU (DataParallel)")

    # 数据加载
    loader = build_val_loader(args.data, args.batch_size, args.num_workers)

    # 重置 tracker
    if sparse_cfg is not None:
        reset_budget_trackers(model if not isinstance(model, nn.DataParallel) else model.module)

    # 评估
    print("\n开始评估 ...")
    results = evaluate(model, loader, device, print_freq=args.print_freq)
    print(f"\n{'='*50}")
    print(f"模型:   {args.model}")
    print(f"Top-1:  {results['top1']:.2f}%")
    print(f"Top-5:  {results['top5']:.2f}%")

    # Budget Report
    avg_ratio = None
    component_ms = {}
    if sparse_cfg is not None:
        base_model = model if not isinstance(model, nn.DataParallel) else model.module

        # ── Token Budget Report ──
        if sparse_cfg.track_budget:
            trackers = get_budget_trackers(base_model)
            if trackers:
                print(f"\n{'─'*50}")
                print("Token Budget Report:")
                for name, tracker in trackers.items():
                    print(f"  {tracker.summary()}")
                avg_ratio = sum(t.avg_ratio for t in trackers.values()) / len(trackers)
                print(f"\n全模型平均 token 保留比例: {avg_ratio * 100:.1f}%")
                print(f"FLOPs 节省估算 (注意力层): ~{(1 - avg_ratio**2) * 100:.1f}%")

                if args.save_dir is not None:
                    os.makedirs(args.save_dir, exist_ok=True)
                    fig = visualize_kept_ratio_per_layer(trackers)
                    fig.savefig(
                        os.path.join(args.save_dir, "budget_report.png"),
                        dpi=150,
                        bbox_inches="tight",
                    )
                    print(f"图表已保存至 {args.save_dir}/budget_report.png")

        # ── 组件延迟 Report ──
        if sparse_cfg.track_latency:
            lat_trackers = get_latency_trackers(base_model)
            if lat_trackers:
                n_layers = len(lat_trackers)
                # 跨层累加，再除以层数得到每层平均
                for c in COMPONENTS:
                    total = sum(lt.avg_ms(c) for lt in lat_trackers.values())
                    component_ms[c] = round(total / n_layers, 4)
                print(f"\n{'─'*50}")
                print("组件平均运行时间 (ms / layer):")
                for c in COMPONENTS:
                    if component_ms[c] > 0:
                        print(f"  {c:<20s}: {component_ms[c]:.3f} ms")

    # ── 写实验日志 ──
    _save_experiment_log(args, results, sparse_cfg, avg_ratio, component_ms)


def _save_experiment_log(args, results: dict, sparse_cfg, avg_ratio, component_ms: dict = None):
    """
    把本次实验的关键指标追加写入 CSV 和 Markdown 日志。

    CSV 列：
      timestamp, model, selector, budget, pruner, threshold, estimator,
      top1, top5, token_retention_pct, flops_reduction_pct,
      total_time_s, latency_ms_per_img, throughput_imgs_s,
      ms_qkv_proj, ms_selector, ms_estimator, ms_pruner, ms_full_attn, ms_proj_out,
      note
    """
    log_path = Path(args.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    token_retention = round(avg_ratio * 100, 2) if avg_ratio is not None else 100.0
    flops_reduction = round((1 - (token_retention / 100) ** 2) * 100, 2) if avg_ratio is not None else 0.0

    comp = component_ms or {}
    row = {
        "timestamp":          datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model":              args.model,
        "selector":           getattr(args, "selector", "none"),
        "budget":             getattr(args, "budget", "-"),
        "pruner":             getattr(args, "pruner", "none"),
        "threshold":          getattr(args, "threshold", "-"),
        "estimator":          getattr(args, "estimator", "none"),
        "top1":               round(results["top1"], 2),
        "top5":               round(results["top5"], 2),
        "token_retention_%":  token_retention,
        "flops_reduction_%":  flops_reduction,
        "total_time_s":       round(results.get("total_time_s", 0), 2),
        "latency_ms_per_img": round(results.get("latency_ms_per_image", 0), 2),
        "throughput_imgs_s":  round(results.get("throughput_imgs_per_sec", 0), 2),
        # 各组件平均耗时（ms/layer），无稀疏注意力时为 0
        "ms_qkv_proj":        comp.get("qkv_proj", 0.0),
        "ms_selector":        comp.get("selector", 0.0),
        "ms_estimator":       comp.get("estimator", 0.0),
        "ms_pruner":          comp.get("pruner", 0.0),
        "ms_full_attn":       comp.get("full_attn", 0.0),
        "ms_proj_out":        comp.get("proj_out", 0.0),
        "note":               args.note,
    }

    # 写 CSV（追加，第一次写入时加表头）
    write_header = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    # 同步写 Markdown 表格（每次重新生成整个表，便于直接粘贴到论文）
    md_path = log_path.with_suffix(".md")
    _write_markdown_table(log_path, md_path)

    print(f"\n实验日志已追加至: {log_path}")
    print(f"Markdown 表格已更新: {md_path}")


def _write_markdown_table(csv_path: Path, md_path: Path):
    """读取全部 CSV 记录，生成 Markdown 实验汇总表。"""
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        return

    headers = list(rows[0].keys())
    lines = []
    lines.append("# 实验结果汇总\n")
    lines.append("> 自动生成，每次运行 `eval_imagenet.py` 后更新。\n")
    lines.append("")

    # Markdown 表头
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for row in rows:
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")

    lines.append("")
    lines.append(f"> 最后更新: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
