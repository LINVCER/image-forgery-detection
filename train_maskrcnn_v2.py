"""
图像篡改 + AI生成检测 Mask R-CNN 训练脚本
改进版：支持阶段性解冻、AUC评估、多类别检测

类别映射:
  0 - Background
  1 - Tamper (篡改拼接)
  2 - AI-Generated (AI生成)
"""

import os
import torch
import torch.nn.functional as F
import torch.multiprocessing as mp
import torch.optim as optim
import numpy as np
from tqdm import tqdm

# 修复 PyTorch DataLoader 共享内存问题
mp.set_sharing_strategy('file_system')
import argparse
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torch.cuda.amp import autocast, GradScaler
from dataset_coco import get_coco_dataloaders


# ============================================================
# 模型组件
# ============================================================
class DropoutFastRCNNPredictor(torch.nn.Module):
    """带 Dropout 的 FastRCNN 预测头"""
    def __init__(self, in_channels, num_classes, dropout_p=0.3):
        super().__init__()
        self.dropout = torch.nn.Dropout(p=dropout_p)
        self.cls_score = torch.nn.Linear(in_channels, num_classes)
        self.bbox_pred = torch.nn.Linear(in_channels, num_classes * 4)

    def forward(self, x):
        if x.dim() == 4:
            x = x.flatten(start_dim=1)
        x = self.dropout(x)
        scores = self.cls_score(x)
        bbox_deltas = self.bbox_pred(x)
        return scores, bbox_deltas


# ============================================================
# 评估指标
# ============================================================
def calculate_dice(pred_masks, target_masks):
    """
    计算 Dice 系数（支持不同尺寸和维度的 mask）

    修复: 统一 [N,H,W] 或 [N,1,H,W] 到 [N,H,W]
    """
    eps = 1e-6

    if pred_masks.numel() == 0 and target_masks.numel() == 0:
        return torch.tensor(1.0)

    if pred_masks.numel() == 0 or target_masks.numel() == 0:
        return torch.tensor(0.0)

    # 统一成 [N,H,W]
    if pred_masks.ndim == 4:
        pred_masks = pred_masks.squeeze(1)

    if target_masks.ndim == 4:
        target_masks = target_masks.squeeze(1)

    pred_combined = (pred_masks > 0.5).any(dim=0).float()
    target_combined = (target_masks > 0.5).any(dim=0).float()

    # 强制 resize 到相同尺寸
    if pred_combined.shape != target_combined.shape:
        pred_combined = F.interpolate(
            pred_combined[None, None],
            size=target_combined.shape[-2:],
            mode="nearest"
        )[0, 0]

    intersection = (pred_combined * target_combined).sum()

    return (
        2.0 * intersection + eps
    ) / (
        pred_combined.sum() +
        target_combined.sum() +
        eps
    )


def calculate_metrics(all_preds, all_labels):
    """计算 AUC、PR-AUC 等指标"""
    if len(all_preds) == 0 or len(all_labels) == 0:
        return {'auc': 0.0, 'pr_auc': 0.0}

    try:
        # ROC-AUC
        auc_score = roc_auc_score(all_labels, all_preds)

        # PR-AUC
        precision, recall, _ = precision_recall_curve(all_labels, all_preds)
        pr_auc_score = auc(recall, precision)

        return {'auc': auc_score, 'pr_auc': pr_auc_score}
    except Exception as e:
        print(f"  [WARN] 指标计算失败: {e}")
        return {'auc': 0.0, 'pr_auc': 0.0}


# ============================================================
# 训练函数
# ============================================================
def train_epoch(model, dataloader, optimizer, scaler, device, epoch, accumulation_steps=4):
    """训练一个 epoch"""
    model.train()
    total_loss = 0
    pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Train]')
    optimizer.zero_grad()

    for idx, (images, targets) in enumerate(pbar):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # AMP 混合精度训练
        with autocast():
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            losses = losses / accumulation_steps

        scaler.scale(losses).backward()

        if (idx + 1) % accumulation_steps == 0 or (idx + 1) == len(dataloader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += losses.item() * accumulation_steps
        pbar.set_postfix({'loss': f'{losses.item()*accumulation_steps:.4f}'})

    return total_loss / len(dataloader)


def validate(model, dataloader, device, epoch, score_thresh=0.3):
    """验证并计算指标（修复版：使用 score 阈值筛选）"""
    model.eval()
    all_dice = []
    all_preds = []
    all_labels = []

    # 调试计数器
    debug_counter = {
        'total': 0,
        'has_target': 0,
        'has_pred_after_thresh': 0,
        'no_pred_after_thresh': 0,
        'max_scores': [],
        'pred_mask_counts_before': [],
        'pred_mask_counts_after': []
    }

    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Val]')
        for batch_idx, (images, targets) in enumerate(pbar):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            with autocast():
                preds = model(images)

            for i, (pred, target) in enumerate(zip(preds, targets)):
                debug_counter['total'] += 1

                # 记录预测信息（筛选前）
                n_pred_before = len(pred['masks'])
                debug_counter['pred_mask_counts_before'].append(n_pred_before)

                # 使用 score 阈值筛选
                if len(pred['scores']) > 0:
                    scores = pred['scores']
                    keep = scores > score_thresh
                    debug_counter['max_scores'].append(scores.max().item())

                    # 筛选后的 masks 和 scores
                    filtered_masks = pred['masks'][keep]
                    filtered_scores = scores[keep]
                    n_pred_after = len(filtered_scores)
                    debug_counter['pred_mask_counts_after'].append(n_pred_after)
                else:
                    filtered_masks = pred['masks']
                    filtered_scores = pred['scores']
                    n_pred_after = 0
                    debug_counter['pred_mask_counts_after'].append(0)

                # 调试：打印前5个样本的详细信息
                if debug_counter['total'] <= 5:
                    print(f"[VAL DEBUG] 样本{debug_counter['total']}:")
                    print(f"  GT masks: {len(target['masks'])}")
                    print(f"  Pred masks (before): {n_pred_before}")
                    print(f"  Pred masks (after thresh={score_thresh}): {n_pred_after}")
                    if len(pred['scores']) > 0:
                        print(f"  scores: {pred['scores'][:5].cpu().numpy()}")
                        print(f"  max_score: {pred['scores'].max().item():.4f}")
                        print(f"  mean_score: {pred['scores'].mean().item():.4f}")

                # Dice 计算（仅对有标注的图像，使用筛选后的 masks）
                if len(target['masks']) > 0:
                    debug_counter['has_target'] += 1

                    if n_pred_after > 0:
                        debug_counter['has_pred_after_thresh'] += 1
                        pred_masks = filtered_masks[:, 0]
                        target_masks = target['masks'].float()
                        dice = calculate_dice(pred_masks, target_masks)
                        all_dice.append(dice.item())
                    else:
                        debug_counter['no_pred_after_thresh'] += 1
                        all_dice.append(0.0)

                    # 收集筛选后的预测概率用于 AUC 计算
                    if n_pred_after > 0:
                        all_preds.extend(filtered_scores.cpu().numpy().tolist())
                        all_labels.extend([1] * n_pred_after)

                else:
                    # 负样本
                    if n_pred_after == 0:
                        all_preds.append(0.0)
                        all_labels.append(0)
                    else:
                        all_preds.extend(filtered_scores.cpu().numpy().tolist())
                        all_labels.extend([0] * n_pred_after)

            if all_dice:
                pbar.set_postfix({'dice': f'{np.mean(all_dice[-len(images):]):.4f}'})

    # 打印调试统计
    print(f"\n[VAL DEBUG] Epoch {epoch} (thresh={score_thresh}):")
    print(f"  有标注样本: {debug_counter['has_target']}")
    print(f"  筛选后有预测: {debug_counter['has_pred_after_thresh']}")
    print(f"  筛选后无预测: {debug_counter['no_pred_after_thresh']}")
    if debug_counter['max_scores']:
        print(f"  最大score均值: {np.mean(debug_counter['max_scores']):.4f}")
    if debug_counter['pred_mask_counts_after']:
        print(f"  平均预测mask数(筛选后): {np.mean(debug_counter['pred_mask_counts_after']):.2f}")
    if debug_counter['max_scores']:
        print(f"  最大score均值: {np.mean(debug_counter['max_scores']):.4f}")
    if debug_counter['pred_mask_counts']:
        avg_masks = np.mean(debug_counter['pred_mask_counts'])
        print(f"  平均预测mask数: {avg_masks:.2f}")

    avg_dice = np.mean(all_dice) if all_dice else 0.0

    # 计算 AUC
    metrics = calculate_metrics(all_preds, all_labels)

    return avg_dice, metrics


# ============================================================
# 骨干网络解冻
# ============================================================
def unfreeze_backbone(model):
    """解冻整个骨干网络"""
    for param in model.backbone.parameters():
        param.requires_grad = True
    print("  [INFO] 骨干网络已全部解冻")


def freeze_backbonelayers(model, unfreeze_from='layer4'):
    """冻结骨干网络底层，只解冻指定层及以上"""
    for name, param in model.backbone.named_parameters():
        if 'fpn' in name:
            param.requires_grad = True
        elif unfreeze_from in name:
            param.requires_grad = True
        else:
            param.requires_grad = False
    print(f"  [INFO] 冻结 backbone，解冻 {unfreeze_from} 及以上")


# ============================================================
# 主训练函数
# ============================================================
def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    print(f'显存优化模式: {"开启" if torch.cuda.is_available() else "CPU模式"}')
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # 加载数据
    print("\n" + "=" * 60)
    print("  加载数据集")
    print("=" * 60)
    train_loader, val_loader = get_coco_dataloaders(
        train_root=args.train_tamper_img,
        train_ann=args.train_tamper_ann,
        val_root=args.val_tamper_img,
        val_ann=args.val_tamper_ann,
        batch_size=args.batch_size,
        num_workers=args.num_workers,  # 多进程加载
        use_cache=False  # 关闭缓存，避免内存压力
    )

    # 构建模型
    print("\n" + "=" * 60)
    print("  构建 Mask R-CNN 模型")
    print("=" * 60)
    model = maskrcnn_resnet50_fpn(pretrained=True)
    num_classes = 2  # Background + Tamper (专注篡改检测)

    # 替换预测头（带 Dropout）
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = DropoutFastRCNNPredictor(
        in_features, num_classes, dropout_p=0.3
    )
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)

    # 阶段性冻结策略
    print(f"  冻结策略: 前 {args.freeze_epochs} epoch 冻结底层，之后全部解冻")
    freeze_backbonelayers(model, unfreeze_from='layer4')

    model.to(device)

    # 优化器
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    scaler = GradScaler()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    # 训练循环
    print("\n" + "=" * 60)
    print("  开始训练")
    print("=" * 60)
    best_score = 0.0
    best_dice = 0.0
    best_auc = 0.0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        # 阶段性解冻：只解冻 layer4 + FPN + Head（不完全解冻）
        if epoch == args.unfreeze_all_epoch + 1:
            print(f"\n  [重要] Epoch {epoch}: 解冻 layer4 + FPN + Head！")
            # 只解冻 layer4 及以上，不冻结整个 backbone
            for name, param in model.backbone.named_parameters():
                if 'layer4' in name or 'fpn' in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False
            # 降低学习率进行微调
            optimizer = optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=args.lr * 0.5,  # 解冻后适当降低学习率
                weight_decay=args.weight_decay
            )
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs - epoch, eta_min=args.lr * 0.01
            )

        # 训练
        train_loss = train_epoch(
            model, train_loader, optimizer, scaler, device, epoch,
            accumulation_steps=args.accumulate
        )
        print(f'\nEpoch {epoch} - Train Loss: {train_loss:.4f}')

        # 验证
        val_dice, val_metrics = validate(model, val_loader, device, epoch)
        print(f'Epoch {epoch} - Val Dice: {val_dice:.4f}')
        print(f'           - Val AUC: {val_metrics["auc"]:.4f}')
        print(f'           - Val PR-AUC: {val_metrics["pr_auc"]:.4f}')

        # 保存最佳模型（基于 Dice + AUC 综合评估）
        combined_score = val_dice * 0.6 + val_metrics['auc'] * 0.4
        if combined_score > best_dice:
            best_dice = combined_score
            best_auc = val_metrics['auc']
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'dice': val_dice,
                'auc': val_metrics['auc'],
                'pr_auc': val_metrics['pr_auc'],
                'optimizer_state_dict': optimizer.state_dict(),
            }, os.path.join(args.checkpoint_dir, 'best_model.pth'))
            print(f'  [Best] 保存最佳模型! Dice={val_dice:.4f}, AUC={val_metrics["auc"]:.4f}')
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\n  [Early Stopping] 连续 {args.patience} 轮无提升，停止训练")
                break

        scheduler.step()

        # 定期保存检查点
        if epoch % args.save_freq == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, os.path.join(args.checkpoint_dir, f'checkpoint_epoch_{epoch}.pth'))

    print("\n" + "=" * 60)
    print("  训练完成！")
    print(f"  最佳综合得分: {best_dice:.4f}")
    print(f"  最佳 AUC: {best_auc:.4f}")
    print("=" * 60)


# ============================================================
# 命令行参数
# ============================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Mask R-CNN Tamper + AI-Gen Detection')

    # 数据路径
    parser.add_argument('--train_tamper_img', type=str, default='./coco_data/train/images')
    parser.add_argument('--train_tamper_ann', type=str, default='./coco_data/train/annotations.json')
    parser.add_argument('--val_tamper_img', type=str, default='./coco_data/val/images')
    parser.add_argument('--val_tamper_ann', type=str, default='./coco_data/val/annotations.json')

    # 训练参数
    parser.add_argument('--batch_size', type=int, default=2, help='每批图像数')
    parser.add_argument('--accumulate', type=int, default=4, help='梯度累积步数 (有效batch = batch_size * accumulate)')
    parser.add_argument('--epochs', type=int, default=50, help='总训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4, help='初始学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='L2正则化系数')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载进程数 (建议CPU核心数-2)')

    # 冻结策略
    parser.add_argument('--freeze_epochs', type=int, default=10, help='前N轮冻结骨干网络底层')
    parser.add_argument('--unfreeze_all_epoch', type=int, default=10, help='第N轮解冻整个骨干网络')

    # 早停
    parser.add_argument('--patience', type=int, default=10, help='早停耐心值')

    # 保存
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints_maskrcnn')
    parser.add_argument('--save_freq', type=int, default=10, help='每N轮保存检查点')

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  图像篡改 + AI生成检测 训练配置")
    print("=" * 60)
    print(f"  Batch Size: {args.batch_size}")
    print(f"  梯度累积: {args.accumulate}")
    print(f"  有效 Batch: {args.batch_size * args.accumulate}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning Rate: {args.lr}")
    print(f"  Weight Decay: {args.weight_decay}")
    print(f"  冻结策略: 前{args.freeze_epochs}轮冻结，之后解冻")
    print(f"  早停耐心: {args.patience}")
    print("=" * 60)

    train(args)
