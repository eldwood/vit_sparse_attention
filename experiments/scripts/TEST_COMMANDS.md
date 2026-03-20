# 所有评估测试命令

数据路径按服务器为准：`/root/autodl-tmp/imagenet`。本地请改成你的 `--data` 路径。

---

## 一、Baseline（全注意力）

```bash
cd /root/transformer

python experiments/eval_imagenet.py \
  --data /root/autodl-tmp/imagenet \
  --model vit_base_patch16_224 \
  --selector none --pruner none \
  --note "baseline"
```

---

## 二、Quest + Top-p（不同 budget）

```bash
# budget=160
python experiments/eval_imagenet.py --data /root/autodl-tmp/imagenet --model vit_base_patch16_224 \
  --selector quest --budget 160 --pruner top_p --threshold 0.9 --note "quest_160_top_p_0.9"

# budget=128
python experiments/eval_imagenet.py --data /root/autodl-tmp/imagenet --model vit_base_patch16_224 \
  --selector quest --budget 128 --pruner top_p --threshold 0.9 --note "quest_128_top_p_0.9"

# budget=96
python experiments/eval_imagenet.py --data /root/autodl-tmp/imagenet --model vit_base_patch16_224 \
  --selector quest --budget 96 --pruner top_p --threshold 0.9 --note "quest_96_top_p_0.9"

# budget=64
python experiments/eval_imagenet.py --data /root/autodl-tmp/imagenet --model vit_base_patch16_224 \
  --selector quest --budget 64 --pruner top_p --threshold 0.9 --note "quest_64_top_p_0.9"

# budget=32
python experiments/eval_imagenet.py --data /root/autodl-tmp/imagenet --model vit_base_patch16_224 \
  --selector quest --budget 32 --pruner top_p --threshold 0.9 --note "quest_32_top_p_0.9"
```

---

## 三、Spatial Quest + Top-p

```bash
python experiments/eval_imagenet.py --data /root/autodl-tmp/imagenet --model vit_base_patch16_224 \
  --selector spatial_quest --budget 128 --pruner top_p --threshold 0.9 \
  --note "spatial_quest_128_top_p_0.9"
```

---

## 四、量化 Estimator（8-bit / 4-bit）

```bash
# 8-bit 量化 K
python experiments/eval_imagenet.py --data /root/autodl-tmp/imagenet --model vit_base_patch16_224 \
  --selector quest --budget 128 --pruner top_p --threshold 0.9 \
  --estimator quantized --quant-bits 8 --note "quest_128_quant8"

# 4-bit 量化 K
python experiments/eval_imagenet.py --data /root/autodl-tmp/imagenet --model vit_base_patch16_224 \
  --selector quest --budget 128 --pruner top_p --threshold 0.9 \
  --estimator quantized --quant-bits 4 --note "quest_128_quant4"
```

---

## 五、消融：仅 Selector（无 Pruner）

```bash
python experiments/eval_imagenet.py --data /root/autodl-tmp/imagenet --model vit_base_patch16_224 \
  --selector quest --budget 64 --pruner none --note "quest_64_no_pruner"
```

---

## 六、Top-k Selector（Oracle，消融用）

```bash
python experiments/eval_imagenet.py --data /root/autodl-tmp/imagenet --model vit_base_patch16_224 \
  --selector topk --budget 128 --pruner top_p --threshold 0.9 --note "topk_128_top_p"
```

---

## 七、不同 Top-p 阈值（消融）

```bash
# threshold=0.85
python experiments/eval_imagenet.py --data /root/autodl-tmp/imagenet --model vit_base_patch16_224 \
  --selector quest --budget 128 --pruner top_p --threshold 0.85 --note "quest_128_top_p_0.85"

# threshold=0.95
python experiments/eval_imagenet.py --data /root/autodl-tmp/imagenet --model vit_base_patch16_224 \
  --selector quest --budget 128 --pruner top_p --threshold 0.95 --note "quest_128_top_p_0.95"
```

---

## 八、指定日志路径 / 保存图表

```bash
python experiments/eval_imagenet.py --data /root/autodl-tmp/imagenet \
  --selector quest --budget 128 --pruner top_p --threshold 0.9 \
  --log-file results/experiment_log.csv \
  --save-dir results/quest_128 \
  --note "quest_128"
```

---

## 九、一键跑完全部（脚本）

```bash
cd /root/transformer
bash experiments/scripts/run_all_eval.sh
```

后台跑（断开 SSH 不中断）：

```bash
cd /root/transformer
nohup bash experiments/scripts/run_all_eval.sh > results/run_all.log 2>&1 &
tail -f results/run_all.log
```

---

## 常用参数速查

| 参数 | 含义 | 示例 |
|------|------|------|
| `--data` | ImageNet 根目录 | `/root/autodl-tmp/imagenet` |
| `--model` | timm 模型名 | `vit_base_patch16_224` |
| `--selector` | none / quest / spatial_quest / topk | `quest` |
| `--budget` | 每 query 最多关注的 key 数 | `128` |
| `--pruner` | none / top_p / threshold | `top_p` |
| `--threshold` | Top-p 阈值 | `0.9` |
| `--estimator` | none / quantized | `quantized` |
| `--quant-bits` | 4 或 8 | `8` |
| `--log-file` | 结果 CSV 路径 | `results/experiment_log.csv` |
| `--save-dir` | budget 图保存目录 | `results/quest_128` |
| `--note` | 备注（写入日志） | `quest_128_baseline` |
| `--batch-size` | batch 大小 | `256` |
| `--device` | cuda / cpu | `cuda` |
