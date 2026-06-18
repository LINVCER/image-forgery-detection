import os
import torch
import torch.optim as optim
import numpy as np
from tqdm import tqdm
import argparse
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from dataset_coco import get_coco_dataloaders

# ---------- 辅助函数：计算整体 Dice ----------
def calculate_dice(pred_masks, target_masks):
    eps = 1e-6
    has_pred = pred_masks.numel() > 0
    has_target = target_masks.numel() > 0

    if not has_pred and not has_target:
        return torch.tensor(1.0, device=pred_masks.device if has_pred else target_masks.device)
    if not has_pred or not has_target:
        return torch.tensor(0.0, device=pred_masks.device if has_pred else target_masks.device)

    pred_combined = (pred_masks > 0.5).any(dim=0).float()
    target_combined = (target_masks > 0.5).any(dim=0).float()
    intersection = (pred_combined * target_combined).sum()
    dice = (2. * intersection + eps) / (pred_combined.sum() + target_combined.sum() + eps)
    return dice

# ---------- 训练一个 epoch ----------
def train_epoch(model, dataloader, optimizer, device, epoch, clip_grad=1.0):
    model.train()
    total_loss = 0
    total_cls_loss = 0
    total_mask_loss = 0
    pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Train]')
    for images, targets in pbar:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        if clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()

        total_loss += losses.item()
        total_cls_loss += loss_dict.get('loss_classifier', 0).item()
        total_mask_loss += loss_dict.get('loss_mask', 0).item()

        pbar.set_postfix({'loss': f'{losses.item():.4f}'})

    avg_loss = total_loss / len(dataloader)
    avg_cls_loss = total_cls_loss / len(dataloader)
    avg_mask_loss = total_mask_loss / len(dataloader)
    return avg_loss, avg_cls_loss, avg_mask_loss

# ---------- 验证（只计算篡改图像上的 Dice）----------
def validate(model, dataloader, device, epoch):
    model.eval()
    all_dice = []
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Val]')
        for images, targets in pbar:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            preds = model(images)
            for pred, target in zip(preds, targets):
                # 只评估有标注的图像（篡改图像）
                if len(target['masks']) == 0:
                    continue
                if len(pred['masks']) > 0:
                    pred_masks = pred['masks'][:, 0]
                    target_masks = target['masks'].float()
                    dice = calculate_dice(pred_masks, target_masks)
                    all_dice.append(dice.item())
                else:
                    all_dice.append(0.0)   # 漏检

            avg_dice_this_batch = np.mean(all_dice[-len(images):]) if all_dice else 0.0
            pbar.set_postfix({'dice': f'{avg_dice_this_batch:.4f}'})

    avg_dice = np.mean(all_dice) if all_dice else 0.0
    return 0.0, 0.0, 0.0, avg_dice

# ---------- 主训练函数 ----------
def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    train_loader, val_loader = get_coco_dataloaders(
        train_root=args.train_image_dir,
        train_ann=args.train_ann_file,
        val_root=args.val_image_dir,
        val_ann=args.val_ann_file,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )

    # 构建 Mask R-CNN 模型
    model = maskrcnn_resnet50_fpn(pretrained=True)
    num_classes = 2
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, hidden_layer, num_classes)
    model.to(device)

    # 加载预训练权重
    if args.checkpoint:
        print(f"Loading checkpoint from {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print("Checkpoint loaded successfully.")

    # 分阶段解冻训练
    if args.stage1_epochs > 0:
        print(f"Stage 1: Freezing backbone for {args.stage1_epochs} epochs")
        for param in model.backbone.parameters():
            param.requires_grad = False
        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                lr=args.lr_stage1, weight_decay=args.weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.stage1_epochs, eta_min=args.lr_stage1 * 0.01)
        best_dice = 0.0
        for epoch in range(1, args.stage1_epochs + 1):
            train_loss, cls_loss, mask_loss = train_epoch(model, train_loader, optimizer, device, epoch, clip_grad=args.clip_grad)
            print(f'\nStage1 Epoch {epoch} - Train Loss: {train_loss:.4f}, Cls Loss: {cls_loss:.4f}, Mask Loss: {mask_loss:.4f}')
            val_loss, _, _, val_dice = validate(model, val_loader, device, epoch)
            print(f'Stage1 Epoch {epoch} - Val Loss: {val_loss:.4f}, Dice: {val_dice:.4f}')
            if val_dice > best_dice:
                best_dice = val_dice
                torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(), 'dice': val_dice},
                           os.path.join(args.checkpoint_dir, 'stage1_best.pth'))
            scheduler.step()
        # 解冻 backbone
        for param in model.backbone.parameters():
            param.requires_grad = True
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
        start_epoch = 1
        best_dice = 0.0
    else:
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
        start_epoch = 1
        best_dice = 0.0

    # 第二阶段（或全阶段）训练
    for epoch in range(start_epoch, args.epochs + 1):
        train_loss, cls_loss, mask_loss = train_epoch(model, train_loader, optimizer, device, epoch, clip_grad=args.clip_grad)
        print(f'\nEpoch {epoch} - Train Loss: {train_loss:.4f}, Cls Loss: {cls_loss:.4f}, Mask Loss: {mask_loss:.4f}')
        val_loss, _, _, val_dice = validate(model, val_loader, device, epoch)
        print(f'Epoch {epoch} - Val Loss: {val_loss:.4f}, Dice: {val_dice:.4f}')
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(), 'dice': val_dice},
                       os.path.join(args.checkpoint_dir, 'best_model.pth'))
            print(f'Saved best model with Dice: {val_dice:.4f}')
        scheduler.step()
        if epoch % args.save_freq == 0:
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict()},
                       os.path.join(args.checkpoint_dir, f'checkpoint_epoch_{epoch}.pth'))
    print(f'Training completed! Best Dice: {best_dice:.4f}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Mask R-CNN for Forgery Detection (Optimized)')
    parser.add_argument('--train_image_dir', type=str, default=r'D:\AAA\Graphical tampering detection\coco_dataset\train\images')
    parser.add_argument('--train_ann_file', type=str, default=r'D:\AAA\Graphical tampering detection\coco_dataset\train\annotations.json')
    parser.add_argument('--val_image_dir', type=str, default=r'D:\AAA\Graphical tampering detection\coco_dataset\val\images')
    parser.add_argument('--val_ann_file', type=str, default=r'D:\AAA\Graphical tampering detection\coco_dataset\val\annotations.json')
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=5e-6, help='Learning rate for stage 2 (unfrozen)')
    parser.add_argument('--lr_stage1', type=float, default=1e-4, help='Learning rate for stage 1 (frozen backbone)')
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints_maskrcnn')
    parser.add_argument('--save_freq', type=int, default=10)
    parser.add_argument('--checkpoint', type=str, default=None, help='Path to pretrained checkpoint to load')
    parser.add_argument('--stage1_epochs', type=int, default=10, help='Number of epochs with frozen backbone (0 to disable)')
    parser.add_argument('--clip_grad', type=float, default=1.0, help='Gradient clipping norm (0 to disable)')
    args = parser.parse_args()
    train(args)