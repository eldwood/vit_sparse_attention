"""
消融实验批量运行脚本

自动遍历以下维度的组合，记录 Top-1 精度和 token 保留率：
  - Selector 类型：quest / spatial_quest / topk
  - Token Budget：64 / 96 / 128 / 160
  - Pruner：top_p / none
  - Estimator：none / quantized (int8)

结果汇总输出到 ablation_results.csv

使用方式：
  python experiments/scripts/run_ablation.py \
      --data /path/to/imagenet \
      --batch-size 256 \
      --output ablation_results.csv
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path
from itertools import product

ROOT = Path(__file__).resolve().parent.parent.parent
EVAL_SCRIPT = ROOT / "experiments" / "eval_imagenet.py"


ABLATION_GRID = {
    "selector":  ["quest", "spatial_quest"],
    "budget":    [64, 96, 128, 160],
    "pruner":    ["top_p", "none"],
    "estimator": ["none", "quantized"],
}

# 排除组合（estimator=quantized 需要 pruner=top_p 或 none 均可，但 selector=topk 无意义）
SKIP_COMBOS = [
    # topk 是 oracle，只在 budget=full 时有意义，已通过 baseline 覆盖
]


def run_eval(data, model, selector, budget, pruner, estimator, batch_size) -> dict:
    cmd = [
        sys.executable, str(EVAL_SCRIPT),
        "--data", data,
        "--model", model,
        "--selector", selector,
        "--budget", str(budget),
        "--pruner", pruner,
        "--estimator", estimator,
        "--batch-size", str(batch_size),
        "--print-freq", "999999",  # 仅打印最终结果
    ]
    print(f"\n运行: selector={selector} budget={budget} pruner={pruner} estimator={estimator}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    output = result.stdout + result.stderr

    top1, top5 = None, None
    for line in output.split("\n"):
        if "Top-1:" in line and "Top-5:" in line:
            parts = line.split()
            for i, p in enumerate(parts):
                if p == "Top-1:":
                    top1 = float(parts[i + 1].rstrip("%"))
                if p == "Top-5:":
                    top5 = float(parts[i + 1].rstrip("%"))

    print(f"  → Top-1={top1}  Top-5={top5}")
    return {"top1": top1, "top5": top5, "output": output}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--model", type=str, default="vit_base_patch16_224")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--output", type=str, default="ablation_results.csv")
    args = p.parse_args()

    rows = []

    # Baseline（全注意力）
    print("=" * 60)
    print("运行 Baseline（全注意力）...")
    res = run_eval(
        args.data, args.model,
        selector="none", budget=197,
        pruner="none", estimator="none",
        batch_size=args.batch_size,
    )
    rows.append({
        "selector": "none", "budget": 197,
        "pruner": "none", "estimator": "none",
        "top1": res["top1"], "top5": res["top5"],
    })

    # 消融网格
    for selector, budget, pruner, estimator in product(
        ABLATION_GRID["selector"],
        ABLATION_GRID["budget"],
        ABLATION_GRID["pruner"],
        ABLATION_GRID["estimator"],
    ):
        # estimator=quantized 只在 pruner=top_p 时有意义（Pruner 才用 Estimator）
        if estimator == "quantized" and pruner == "none":
            continue

        res = run_eval(
            args.data, args.model,
            selector=selector, budget=budget,
            pruner=pruner, estimator=estimator,
            batch_size=args.batch_size,
        )
        rows.append({
            "selector": selector, "budget": budget,
            "pruner": pruner, "estimator": estimator,
            "top1": res["top1"], "top5": res["top5"],
        })

    # 写入 CSV
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["selector", "budget", "pruner", "estimator", "top1", "top5"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n消融实验完成！结果保存至 {args.output}")

    # 打印汇总表
    print(f"\n{'selector':<16} {'budget':>8} {'pruner':>12} {'estimator':>12} {'Top-1':>8} {'Top-5':>8}")
    print("-" * 70)
    for row in rows:
        print(
            f"{row['selector']:<16} {row['budget']:>8} {row['pruner']:>12} "
            f"{row['estimator']:>12} {row['top1']:>8.2f} {row['top5']:>8.2f}"
        )


if __name__ == "__main__":
    main()
