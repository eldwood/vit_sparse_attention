"""
ViT 稀疏注意力 Fine-tuning 脚本（正式版）

策略：在预训练 ViT 权重基础上，以 Knowledge Distillation (KD) 辅助 fine-tune，
让稀疏注意力模型（Student）向全注意力模型（Teacher）对齐 soft logit，
避免稀疏引入的精度损失。

训练流程：
  1. 加载全注意力 Teacher（冻结参数）
  2. 从同一预训练权重初始化稀疏 Student
  3. 联合优化：CE(student_logit, label) + λ·KL(student, teacher)
  4. 每 epoch 在 val 上计算 Top-1/5，保存最优 checkpoint

使用示例：
  python experiments/train.py \
      --data /path/to/imagenet \
      --model vit_base_patch16_224 \
      --selector quest --budget 128 --threshold 0.9 \
      --epochs 10 --lr 1e-5 --batch-size 128 \
      --kd-alpha 0.5 --kd-temp 4.0 \
      --output-dir ./checkpoints

注意：
  - 通常只需 fine-tune 5-10 个 epoch（全量训练 300 epoch 不现实）
  - 建议先用 eval_imagenet.py 确认 zero-shot 精度，再决定是否需要 fine-tune
  - 单张 A100/V100-32G 可以跑 batch=128，消费级 GPU 建议 batch=32-64
"""

import argparse
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as T
import torchvision.datasets as datasets

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vit_sparse_attn.models.vit_sparse import build_sparse_vit, SparseConfig
from vit_sparse_attn.utils.metrics import accuracy, AverageMeter


# ──────────────────────────────────────────
# 数据加载
# ──────────────────────────────────────────

def build_loaders(data_root: str, batch_size: int, num_workers: int):
    # ImageNet 官方标准 augmentation（DeiT 风格）
    train_transform = T.Compose([
        T.RandomResizedCrop(224, interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_transform = T.Compose([
        T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    train_ds = datasets.ImageFolder(os.path.join(data_root, "train"), train_transform)
    val_ds = datasets.ImageFolder(os.path.join(data_root, "val"), val_transform)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size * 2, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    print(f"Train: {len(train_ds)} images | Val: {len(val_ds)} images")
    return train_loader, val_loader


# ──────────────────────────────────────────
# Knowledge Distillation Loss
# ──────────────────────────────────────────

class KDLoss(nn.Module):
    """
    CE(student, label) + alpha * KL(student || teacher)

    KL 项使用温度 T 软化 logit，鼓励 student 模仿 teacher 的概率分布。
    """

    def __init__(self, alpha: float = 0.5, temperature: float = 4.0):
        super().__init__()
        self.alpha = alpha
        self.T = temperature
        self.ce = nn.CrossEntropyLoss()
        self.kl = nn.KLDivLoss(reduction="batchmean")

    def forward(self, student_logit, teacher_logit, target):
        loss_ce = self.ce(student_logit, target)
        if self.alpha > 0 and teacher_logit is not None:
            student_soft = torch.log_softmax(student_logit / self.T, dim=-1)
            teacher_soft = torch.softmax(teacher_logit / self.T, dim=-1)
            loss_kd = self.kl(student_soft, teacher_soft) * (self.T ** 2)
            return (1 - self.alpha) * loss_ce + self.alpha * loss_kd
        return loss_ce


# ──────────────────────────────────────────
# 训练 / 验证一个 epoch
# ──────────────────────────────────────────

def train_one_epoch(
    student, teacher, loader, optimizer, criterion, device, epoch, print_freq=50
):
    student.train()
    if teacher is not None:
        teacher.eval()

    loss_meter = AverageMeter("Loss")
    top1 = AverageMeter("Top-1")
    batch_time = AverageMeter("Time")

    end = time.time()
    for i, (images, targets) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        student_logit = student(images)

        teacher_logit = None
        if teacher is not None:
            with torch.no_grad():
                teacher_logit = teacher(images)

        loss = criterion(student_logit, teacher_logit, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        acc1 = accuracy(student_logit, targets, topk=(1,))[0]
        loss_meter.update(loss.item(), images.size(0))
        top1.update(acc1, images.size(0))
        batch_time.update(time.time() - end)
        end = time.time()

        if (i + 1) % print_freq == 0:
            print(
                f"Epoch [{epoch}] [{i+1}/{len(loader)}] "
                f"Loss: {loss_meter.avg:.4f}  Top-1: {top1.avg:.2f}%  "
                f"Time: {batch_time.avg:.2f}s/batch"
            )

    return {"loss": loss_meter.avg, "top1": top1.avg}


@torch.no_grad()
def validate(model, loader, device, print_freq=50):
    model.eval()
    top1 = AverageMeter("Top-1")
    top5 = AverageMeter("Top-5")

    for i, (images, targets) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outputs = model(images)
        acc1, acc5 = accuracy(outputs, targets, topk=(1, 5))
        top1.update(acc1, images.size(0))
        top5.update(acc5, images.size(0))

        if (i + 1) % print_freq == 0 or (i + 1) == len(loader):
            print(f"  Val [{i+1}/{len(loader)}] Top-1: {top1.avg:.2f}%  Top-5: {top5.avg:.2f}%")

    return {"top1": top1.avg, "top5": top5.avg}


# ──────────────────────────────────────────
# 主函数
# ──────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="ViT Sparse Attention Fine-tuning")
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--model", type=str, default="vit_base_patch16_224")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-5,
                   help="学习率，fine-tune 建议使用较小值（1e-5 ~ 5e-5）")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=int, default=1,
                   help="线性 warmup 的 epoch 数")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")

    # 稀疏配置
    p.add_argument("--selector", type=str, default="quest",
                   choices=["none", "quest", "spatial_quest", "topk"])
    p.add_argument("--budget", type=int, default=128)
    p.add_argument("--chunk-size", type=int, default=16)
    p.add_argument("--grid-size", type=int, default=14)
    p.add_argument("--window-size", type=int, default=4)
    p.add_argument("--pruner", type=str, default="top_p",
                   choices=["none", "top_p", "threshold"])
    p.add_argument("--threshold", type=float, default=0.9)
    p.add_argument("--estimator", type=str, default="none",
                   choices=["none", "quantized"])
    p.add_argument("--quant-bits", type=int, default=8)

    # KD 参数
    p.add_argument("--kd-alpha", type=float, default=0.5,
                   help="KD 损失权重，0 = 纯 CE，1 = 纯 KD")
    p.add_argument("--kd-temp", type=float, default=4.0,
                   help="KD 温度系数")
    p.add_argument("--no-teacher", action="store_true",
                   help="不使用 Teacher（纯 CE fine-tune）")

    p.add_argument("--output-dir", type=str, default="./checkpoints")
    p.add_argument("--resume", type=str, default=None,
                   help="从 checkpoint 恢复训练")
    p.add_argument("--print-freq", type=int, default=100)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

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
        track_budget=False,  # 训练时不需要统计
    )

    # Student（稀疏注意力）
    print("构建 Student 模型（稀疏注意力）...")
    student = build_sparse_vit(args.model, pretrained=True, sparse_cfg=sparse_cfg)
    student = student.to(device)

    # Teacher（全注意力，冻结）
    teacher = None
    if not args.no_teacher:
        print("构建 Teacher 模型（全注意力，冻结）...")
        teacher = build_sparse_vit(args.model, pretrained=True, sparse_cfg=None)
        teacher = teacher.to(device)
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher.eval()

    # 数据
    train_loader, val_loader = build_loaders(args.data, args.batch_size, args.num_workers)

    # 优化器：AdamW（fine-tune 标配）
    optimizer = optim.AdamW(
        [p for p in student.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # 学习率调度：cosine decay with warmup
    total_steps = len(train_loader) * args.epochs
    warmup_steps = len(train_loader) * args.warmup_epochs

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + torch.cos(torch.tensor(3.14159 * progress)).item()))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    criterion = KDLoss(alpha=args.kd_alpha, temperature=args.kd_temp)

    # 从 checkpoint 恢复
    start_epoch = 0
    best_top1 = 0.0
    if args.resume is not None and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        student.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_top1 = ckpt.get("best_top1", 0.0)
        print(f"从 {args.resume} 恢复训练（epoch {start_epoch}，best_top1={best_top1:.2f}%）")

    # 训练循环
    print(f"\n开始训练（共 {args.epochs} epochs）...")
    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{args.epochs}  LR={optimizer.param_groups[0]['lr']:.2e}")

        train_metrics = train_one_epoch(
            student, teacher, train_loader, optimizer, criterion,
            device, epoch + 1, print_freq=args.print_freq,
        )
        scheduler.step()

        val_metrics = validate(student, val_loader, device, print_freq=args.print_freq)

        print(
            f"\nEpoch {epoch+1} 结果: "
            f"Train Loss={train_metrics['loss']:.4f}  "
            f"Val Top-1={val_metrics['top1']:.2f}%  "
            f"Val Top-5={val_metrics['top5']:.2f}%"
        )

        is_best = val_metrics["top1"] > best_top1
        best_top1 = max(best_top1, val_metrics["top1"])

        # 保存 checkpoint
        ckpt = {
            "epoch": epoch,
            "model": student.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_top1": best_top1,
            "val_top1": val_metrics["top1"],
            "sparse_cfg": vars(sparse_cfg),
            "model_name": args.model,
        }
        ckpt_path = os.path.join(args.output_dir, f"epoch_{epoch+1:03d}.pth")
        torch.save(ckpt, ckpt_path)

        if is_best:
            best_path = os.path.join(args.output_dir, "best.pth")
            torch.save(ckpt, best_path)
            print(f"  *** 新最优！Top-1={best_top1:.2f}% → 保存至 {best_path}")

    print(f"\n训练完成！最优 Val Top-1: {best_top1:.2f}%")
    print(f"Checkpoint 目录: {args.output_dir}")


if __name__ == "__main__":
    main()
