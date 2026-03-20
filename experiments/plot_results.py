"""
绘制实验结果的图表（排除 spatial_quest，留待后续研究）
输出到 results/figures/

包含图表：
  fig1 ~ fig4: 准确率 / FLOPs / 延迟对比（从 experiment_log.csv 读取）
  fig5:        各组件平均运行时间堆叠柱状图（从 latency_all.json 读取）
"""
import json
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

matplotlib.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
CSV_PATH = os.path.join(PROJECT_ROOT, "results", "experiment_log.csv")
LATENCY_JSON = os.path.join(PROJECT_ROOT, "results", "latency_all.json")
OUT_DIR = os.path.join(PROJECT_ROOT, "results", "figures")


def load_data():
    df = pd.read_csv(CSV_PATH)
    
    # 排除 quest_64_no_pruner（token_retention/flops_reduction 无意义）
    df = df[~((df["selector"] == "quest") & (df["pruner"] == "none") & (df["budget"] == 64))]
    # baseline 多次重复，只保留一条
    baseline = df[df["selector"] == "none"].drop_duplicates(subset=["top1", "top5"]).iloc[:1]
    others = df[df["selector"] != "none"]
    return pd.concat([baseline, others], ignore_index=True)


def load_data_full():
    """加载全部数据（含 no_pruner 等消融配置），供 fig5 组件时间图使用。"""
    df = pd.read_csv(CSV_PATH)
    baseline = df[df["selector"] == "none"].drop_duplicates(subset=["top1", "top5"]).iloc[:1]
    others = df[df["selector"] != "none"]
    return pd.concat([baseline, others], ignore_index=True)


def fig1_top1_vs_flops(df: pd.DataFrame):
    """图1：Top-1 准确率 vs FLOPs 减少比例（Quest+Top-p 主曲线 + 其他配置）"""
    fig, ax = plt.subplots(figsize=(7, 5))

    # Baseline
    b = df[df["selector"] == "none"].iloc[0]
    ax.scatter(
        b["flops_reduction_%"],
        b["top1"],
        s=120,
        c="#2ecc71",
        zorder=5,
        label="Full Attention (baseline)",
        edgecolors="black",
        linewidths=1.5,
    )

    # Quest + Top-p 主曲线（按 budget 排序）
    quest_top_p = df[
        (df["selector"] == "quest")
        & (df["pruner"] == "top_p")
        & (df["estimator"] == "none")
    ].sort_values("budget", ascending=False)
    if len(quest_top_p) > 0:
        ax.plot(
            quest_top_p["flops_reduction_%"],
            quest_top_p["top1"],
            "o-",
            color="#3498db",
            linewidth=2,
            markersize=8,
            label="Quest + Top-p (budget sweep)",
        )
        for _, r in quest_top_p.iterrows():
            ax.annotate(
                f"B={r['budget']}",
                (r["flops_reduction_%"], r["top1"]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=9,
                alpha=0.9,
            )

    # Quest 128 + quantized
    q_quant = df[
        (df["selector"] == "quest")
        & (df["pruner"] == "top_p")
        & (df["estimator"] == "quantized")
    ]
    if len(q_quant) > 0:
        r = q_quant.iloc[0]
        ax.scatter(
            r["flops_reduction_%"],
            r["top1"],
            s=100,
            marker="s",
            c="#9b59b6",
            zorder=5,
            label="Quest-128 + Quant(8bit)",
            edgecolors="black",
            linewidths=1,
        )

    ax.set_xlabel("FLOPs 减少比例 (%)", fontsize=12)
    ax.set_ylabel("Top-1 准确率 (%)", fontsize=12)
    ax.set_title("ViT-B 稀疏注意力：准确率与计算量权衡", fontsize=14)
    ax.legend(loc="lower left", fontsize=10)
    ax.set_xlim(-2, 105)
    ax.set_ylim(70, 83)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def fig2_bar_comparison(df: pd.DataFrame):
    """图2：各配置 Top-1 与 FLOPs 减少 对比柱状图"""
    order = [
        "Baseline",
        "Quest-160",
        "Quest-128",
        "Quest-96",
        "Quest-64",
        "Quest-32",
        "Quest-128 + Quant8",
    ]
    rows = []
    for _, r in df.iterrows():
        if r["selector"] == "none":
            label = "Baseline"
        elif r["estimator"] == "quantized":
            label = "Quest-128 + Quant8"
        else:
            label = f"Quest-{int(r['budget'])}"
        rows.append(
            {
                "label": label,
                "top1": r["top1"],
                "flops_reduction": r["flops_reduction_%"],
            }
        )
    sub = pd.DataFrame(rows)
    ord_map = {lb: i for i, lb in enumerate(order)}
    sub["_order"] = sub["label"].map(lambda x: ord_map.get(x, 999))
    sub = sub.sort_values("_order").drop(columns=["_order"])

    fig, ax1 = plt.subplots(figsize=(9, 5))
    x = range(len(sub))
    w = 0.35

    b1 = ax1.bar([i - w / 2 for i in x], sub["top1"], width=w, color="#3498db", label="Top-1 (%)")
    ax1.set_ylabel("Top-1 准确率 (%)", fontsize=12)
    ax1.set_ylim(70, 84)
    ax1.axhline(80.99, color="gray", linestyle="--", alpha=0.7, label="Baseline 80.99%")

    ax2 = ax1.twinx()
    b2 = ax2.bar(
        [i + w / 2 for i in x],
        sub["flops_reduction"],
        width=w,
        color="#e67e22",
        alpha=0.8,
        label="FLOPs 减少 (%)",
    )
    ax2.set_ylabel("FLOPs 减少比例 (%)", fontsize=12)
    ax2.set_ylim(-5, 105)

    ax1.set_xticks(x)
    ax1.set_xticklabels(sub["label"], rotation=30, ha="right")
    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")
    ax1.set_title("各配置 Top-1 与 FLOPs 减少对比", fontsize=14)
    fig.tight_layout()
    return fig


def fig3_accuracy_vs_budget(df: pd.DataFrame):
    """图3：Quest+Top-p 随 budget 变化的 Top-1 / Top-5"""
    quest = df[
        (df["selector"] == "quest")
        & (df["pruner"] == "top_p")
        & (df["estimator"] == "none")
    ].sort_values("budget")
    if len(quest) == 0:
        return None

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(
        quest["budget"],
        quest["top1"],
        "o-",
        color="#3498db",
        linewidth=2,
        markersize=8,
        label="Top-1",
    )
    ax.plot(
        quest["budget"],
        quest["top5"],
        "s--",
        color="#9b59b6",
        linewidth=2,
        markersize=6,
        label="Top-5",
    )
    ax.axhline(80.99, color="gray", linestyle=":", alpha=0.7, label="Baseline Top-1")
    ax.set_xlabel("Selector 预算 (budget)", fontsize=12)
    ax.set_ylabel("准确率 (%)", fontsize=12)
    ax.set_title("Quest + Top-p：预算对准确率的影响", fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def fig4_latency(df: pd.DataFrame):
    """图4：各配置推理延迟"""
    rows = []
    for _, r in df.iterrows():
        if r["selector"] == "none":
            label = "Baseline"
        elif r["estimator"] == "quantized":
            label = "Quest-128 + Quant8"
        else:
            label = f"Quest-{int(r['budget'])}"
        rows.append({"label": label, "latency_ms": r["latency_ms_per_img"]})
    sub = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(sub["label"], sub["latency_ms"], color="#16a085", alpha=0.8)
    ax.axvline(
        sub[sub["label"] == "Baseline"]["latency_ms"].values[0],
        color="gray",
        linestyle="--",
        alpha=0.7,
    )
    ax.set_xlabel("单张图片推理延迟 (ms)", fontsize=12)
    ax.set_title("各配置推理延迟对比", fontsize=14)
    ax.grid(True, alpha=0.3, axis="x")
    fig.tight_layout()
    return fig


def fig5_component_latency(df: pd.DataFrame) -> plt.Figure:
    """图5：各配置下每个组件的平均运行时间（堆叠柱状图，ms/layer）"""
    # 从 CSV 直接读取组件时间数据
    COMP_ORDER  = ["ms_qkv_proj", "ms_selector", "ms_estimator", "ms_pruner", "ms_full_attn", "ms_proj_out"]
    COMP_LABELS = ["QKV Proj", "Selector", "Estimator", "Pruner", "Full Attn", "Proj Out"]
    COMP_COLORS = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#b07aa1"]

    # 生成配置标签
    configs = []
    for _, r in df.iterrows():
        if r["selector"] == "none":
            label = "Baseline"
        elif r["estimator"] == "quantized":
            label = f"Quest-{int(r['budget'])}+Quant"
        elif r["pruner"] == "none":
            label = f"Quest-{int(r['budget'])}-NoPruner"
        else:
            label = f"Quest-{int(r['budget'])}"
        configs.append(label)

    n = len(configs)
    x = np.arange(n)
    width = 0.55

    fig, ax = plt.subplots(figsize=(max(8, n * 1.4), 5))

    bottoms = np.zeros(n)
    for comp_col, label, color in zip(COMP_ORDER, COMP_LABELS, COMP_COLORS):
        values = df[comp_col].values.astype(float)
        bars = ax.bar(x, values, width, bottom=bottoms, label=label, color=color, alpha=0.88)
        # 在每段中间标注数值（只标 > 0.5ms 的段，避免拥挤）
        for xi, (val, bot) in enumerate(zip(values, bottoms)):
            if val > 0.5:
                ax.text(
                    xi, bot + val / 2,
                    f"{val:.1f}",
                    ha="center", va="center",
                    fontsize=7.5, color="white", fontweight="bold",
                )
        bottoms += values

    # 在柱顶标各组件耗时之和（与 Y 轴单位一致，ms/layer）
    for xi in range(n):
        ax.text(xi, bottoms[xi] + 0.1, f"{bottoms[xi]:.1f}ms",
                ha="center", va="bottom", fontsize=8, color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("平均耗时 (ms / layer)", fontsize=12)
    ax.set_title("各配置组件平均运行时间分解", fontsize=14)
    ax.legend(loc="upper right", fontsize=9, ncol=2)
    ax.set_ylim(0, bottoms.max() * 1.15)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_data()
    df_full = load_data_full()  # 含 no_pruner 等消融配置，供 fig5 使用

    for name, fn, data in [
        ("fig1_top1_vs_flops",      fig1_top1_vs_flops,      df),
        ("fig2_bar_comparison",     fig2_bar_comparison,     df),
        ("fig3_accuracy_vs_budget", fig3_accuracy_vs_budget, df),
        ("fig4_latency",            fig4_latency,            df),
        ("fig5_component_latency",  fig5_component_latency,  df_full),
    ]:
        fig = fn(data)
        if fig is not None:
            path = os.path.join(OUT_DIR, f"{name}.png")
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved: {path}")
    print(f"Done. Figures saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
