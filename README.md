# ViT 自适应稀疏注意力（正式版）

> 毕业设计：视觉Transformer中自适应稀疏注意力机制
>
> 将 Twilight 的 **Select-then-Prune** 架构从 NLP（LLM）迁移到 Vision（ViT），
> 在 ImageNet-1K 上实现准确率接近全注意力 baseline，同时大幅降低注意力计算量。

---

## 项目结构

```
transformer/
├── vit_sparse_attn/          # 核心库
│   ├── attention.py          # ViTSparseAttention（Select-then-Prune 主逻辑）
│   ├── selectors/            # Selector 实现
│   │   ├── base_selector.py
│   │   ├── quest_selector.py         # Quest Selector（1D chunk）
│   │   ├── spatial_quest_selector.py # Spatial Quest（2D window，创新点）
│   │   └── topk_selector.py          # Oracle TopK（消融基准）
│   ├── pruners/              # Pruner 实现
│   │   ├── base_pruner.py
│   │   ├── top_p_pruner.py           # Top-p Pruner（自适应，核心）
│   │   └── threshold_pruner.py       # 固定阈值 Pruner（消融）
│   ├── estimators/           # Weight Estimator（量化加速）
│   │   ├── base_estimator.py
│   │   └── quantized_estimator.py    # 4/8-bit 量化 K
│   ├── models/
│   │   └── vit_sparse.py     # build_sparse_vit()，权重迁移入口
│   └── utils/
│       ├── budget_tracker.py # 统计各层实际 token 保留量
│       ├── metrics.py        # accuracy, AverageMeter
│       └── visualization.py  # 注意力 mask 可视化
│
├── experiments/
│   ├── eval_imagenet.py      # ImageNet-1K 评估（zero-shot）
│   └── train.py              # Fine-tuning + Knowledge Distillation
│
├── vit_twilight/             # Demo 简化版（CIFAR-10 / Tiny-ImageNet）
├── Twilight-main/            # 参考代码（原始 Twilight 论文实现）
└── 相关文档/                  # 毕设文档、论文翻译、学习笔记
```

---

## 安装

```bash
# 1. 创建 conda 环境
conda create -n vit_sparse python=3.10
conda activate vit_sparse

# 2. 安装 PyTorch（根据 CUDA 版本选择）
conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia

# 3. 安装其他依赖
pip install -r requirements.txt
```

---

## 快速使用

### 零样本评估（Zero-shot Eval）

```bash
# 全注意力 Baseline（不替换任何层）
python experiments/eval_imagenet.py \
    --data /path/to/imagenet \
    --model vit_base_patch16_224 \
    --selector none --pruner none

# Quest + Top-p（主实验）
python experiments/eval_imagenet.py \
    --data /path/to/imagenet \
    --model vit_base_patch16_224 \
    --selector quest --budget 128 \
    --pruner top_p --threshold 0.9 \
    --save-dir ./results/quest_128

# Spatial Quest（空间感知，创新点）
python experiments/eval_imagenet.py \
    --data /path/to/imagenet \
    --selector spatial_quest --budget 128 \
    --window-size 4 \
    --pruner top_p --threshold 0.9

# 量化 Estimator（加速版）
python experiments/eval_imagenet.py \
    --data /path/to/imagenet \
    --selector quest --budget 128 \
    --pruner top_p --threshold 0.9 \
    --estimator quantized --quant-bits 8
```

### Fine-tuning（知识蒸馏）

```bash
python experiments/train.py \
    --data /path/to/imagenet \
    --model vit_base_patch16_224 \
    --selector quest --budget 128 \
    --pruner top_p --threshold 0.9 \
    --epochs 10 --lr 1e-5 --batch-size 128 \
    --kd-alpha 0.5 --kd-temp 4.0 \
    --output-dir ./checkpoints/quest_128_kd
```

---

## 核心设计：Select-then-Prune

```
输入 x [B, N, C]
        │
        ▼
  QKV 投影
        │
    ┌───┴──────────────┐
    │    Step 1        │
    │   Selector       │  Quest / Spatial Quest / TopK
    │ (粗筛候选 token)  │  token_budget: 197 → 128
    └───┬──────────────┘
        │  select_mask [B, H, N, N] bool
        ▼
  QK scores (未选中位置 → -inf)
        │
    ┌───┴──────────────┐
    │  Step 2 (可选)   │
    │   Estimator      │  4/8-bit 量化 K 估算分数
    └───┬──────────────┘
        │
    ┌───┴──────────────┐
    │    Step 3        │
    │    Pruner        │  Top-p 自适应剪枝
    │ (精细剪枝)        │  128 → ~64 (自适应)
    └───┬──────────────┘
        │  final_mask
        ▼
  Softmax + 加权求和
        │
  输出投影 proj
        │
        ▼
  输出 [B, N, C]
```

---

## 实验设计

| 实验 | Selector | Budget | Pruner | p | Top-1 | FLOPs 节省 |
|------|----------|--------|--------|---|-------|------------|
| Baseline | - | 197 | - | - | ~81.3% | 0% |
| Quest-128 | Quest | 128 | Top-p | 0.9 | TBD | ~55% |
| Quest-96 | Quest | 96 | Top-p | 0.9 | TBD | ~65% |
| Quest-64 | Quest | 64 | Top-p | 0.9 | TBD | ~75% |
| SpatialQuest-128 | Spatial | 128 | Top-p | 0.9 | TBD | ~55% |
| Quest+Quant-128 | Quest | 128 | Top-p | 0.9 | TBD | ~55% |

> TBD = 待实验填充

---

## 关键参数说明

| 参数 | 含义 | 推荐值 |
|------|------|--------|
| `--budget` | Selector 粗筛后保留的 key token 数（ViT-B/16 共 197 tokens） | 64 ~ 160 |
| `--threshold` | Top-p 阈值，越大保留越多 | 0.85 ~ 0.95 |
| `--chunk-size` | Quest 的 chunk 大小 | 16 |
| `--window-size` | Spatial Quest 的 2D 窗口（window²=chunk patch 数） | 4 |
| `--kd-alpha` | KD 损失占比，0=纯CE，建议0.3~0.7 | 0.5 |
| `--lr` | Fine-tune 学习率 | 1e-5 |

---

## 与 Demo 版（vit_twilight/）的区别

| 对比项 | vit_twilight（Demo） | vit_sparse_attn（正式版） |
|--------|---------------------|--------------------------|
| 数据集 | CIFAR-10 / Tiny-ImageNet | **ImageNet-1K** |
| 模型 | ViT-Tiny / ViT-Small | **ViT-Base / ViT-Large** |
| 实现方式 | 猴子补丁（monkey-patch） | **独立 nn.Module，权重迁移** |
| Selector | Quest（1D） | Quest + **Spatial Quest（2D）** |
| Estimator | 4/8-bit | 4/8-bit（独立模块） |
| 训练支持 | 无 | **KD Fine-tuning** |
| 代码结构 | 单文件 | **模块化（selectors/pruners/estimators）** |

---

## 参考文献

- **Twilight**: "Twilight: Adaptive Attention Sparsity with Hierarchical Top-p Pruning" (2024)
- **ViT**: "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale" (Dosovitskiy et al., 2020)
- **Quest**: "Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference" (2024)
- **DynamicViT**: "DynamicViT: Efficient Vision Transformers with Dynamic Token Sparsification" (2021)
- **DeiT**: "Training data-efficient image transformers & distillation through attention" (2021)
