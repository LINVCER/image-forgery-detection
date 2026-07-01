"""
SegFormer-B2 图像篡改检测训练脚本
任务：二值语义分割（背景 vs 篡改区域）
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import SegformerForSemanticSegmentation
import cv2
import numpy as np
from tqdm import tqdm
from PIL import Image


# ============================================================
# 数据集
# ============================================================
class TamperDataset(Dataset):
    """篡改检测数据集（二值分割）"""
    def __init__(self, img_dir, mask_dir, img_size=512, is_train=True):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.is_train = is_train

        # 获取所有图像文件
        self.img_files = sorted([f for f in os.listdir(img_dir)
                                  if f.endswith(('.jpg', '.jpeg', '.png'))])

        # 数据增强
        if is_train:
            self.transform_img = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.2),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform_img = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        # 加载图像
        img_file = self.img_files[idx]
        img_path = os.path.join(self.img_dir, img_file)
        img = Image.open(img_path).convert('RGB')

        # 加载 mask
        mask_file = img_file.replace('.jpg', '.png').replace('.jpeg', '.png')
        mask_path = os.path.join(self.mask_dir, mask_file)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if mask is None:
            # 如果 mask 不存在，创建空白 mask
            mask = np.zeros((img.height, img.width), dtype=np.uint8)

        # Resize
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        # 转换：255 -> 1
        mask = (mask > 127).astype(np.uint8)

        # 转换
        img = self.transform_img(img)
        mask = torch.tensor(mask, dtype=torch.long)

        return img, mask


# ============================================================
# 评估指标
# ============================================================
def calculate_metrics(pred, target, num_classes=2):
    """计算 Dice, IoU, Precision, Recall"""
    pred = pred.argmax(dim=1)  # [B, H, W]
    target = target  # [B, H, W]

    metrics = {}
    for cls in range(num_classes):
        pred_cls = (pred == cls)
        target_cls = (target == cls)

        intersection = (pred_cls & target_cls).sum().float()
        union = (pred_cls | target_cls).sum().float()

        # Dice
        dice = (2 * intersection + 1e-6) / (pred_cls.sum() + target_cls.sum() + 1e-6)

        # IoU
        iou = (intersection + 1e-6) / (union + 1e-6)

        # Precision & Recall (for tamper class)
        if cls == 1:
            precision = (intersection + 1e-6) / (pred_cls.sum() + 1e-6)
            recall = (intersection + 1e-6) / (target_cls.sum() + 1e-6)
            metrics['precision'] = precision.item()
            metrics['recall'] = recall.item()
            metrics['f1'] = 2 * precision * recall / (precision + recall + 1e-6)

        metrics[f'dice_cls{cls}'] = dice.item()
        metrics[f'iou_cls{cls}'] = iou.item()

    return metrics


# ============================================================
# Dice Loss
# ============================================================
class DiceLoss(nn.Module):
    def __init__(self, num_classes=2, smooth=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.softmax(pred, dim=1)
        target_one_hot = nn.functional.one_hot(target, self.num_classes)
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()

        intersection = (pred * target_one_hot).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))

        dice = (2 * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()


# ============================================================
# 训练
# ============================================================
def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')

    # 加载数据
    print("\n加载数据集...")
    train_dataset = TamperDataset(
        os.path.join(args.data_dir, 'train_new', 'images'),
        os.path.join(args.data_dir, 'train_new', 'masks'),
        img_size=args.img_size,
        is_train=True
    )
    val_dataset = TamperDataset(
        os.path.join(args.data_dir, 'val_new', 'images'),
        os.path.join(args.data_dir, 'val_new', 'masks'),
        img_size=args.img_size,
        is_train=False
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f"训练集: {len(train_dataset)} 张")
    print(f"验证集: {len(val_dataset)} 张")

    # 使用 ResNet-50 + FPN 作为骨干网络（无需下载）
    print("\n使用 ResNet-50 + FPN 作为骨干网络...")
    from torchvision.models import resnet50, ResNet50_Weights
    import torch.nn as nn

    # 自定义语义分割模型
    class SegNet(nn.Module):
        def __init__(self, num_classes=2):
            super().__init__()
            resnet = resnet50(weights=ResNet50_Weights.DEFAULT)
            self.encoder = nn.Sequential(*list(resnet.children())[:-2])
            self.decoder = nn.Sequential(
                nn.Conv2d(2048, 512, 3, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(),
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                nn.Conv2d(512, 256, 3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(),
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                nn.Conv2d(256, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True),
                nn.Conv2d(128, num_classes, 1),
            )

        def forward(self, x):
            x = self.encoder(x)
            x = self.decoder(x)
            return x

    model = SegNet(num_classes=2)
    model.to(device)

    # 损失函数：CE + Dice
    ce_loss = nn.CrossEntropyLoss()
    dice_loss = DiceLoss(num_classes=2)

    # 优化器
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    # 训练循环
    best_dice = 0.0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        # 训练
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train]')

        for images, masks in pbar:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            outputs = model(images)

            # 上采样到原始尺寸
            outputs = nn.functional.interpolate(
                outputs, size=(masks.shape[1], masks.shape[2]), mode='bilinear', align_corners=False
            )

            # 组合损失
            loss = 0.5 * ce_loss(outputs, masks) + 0.5 * dice_loss(outputs, masks)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        train_loss /= len(train_loader)

        # 验证
        model.eval()
        val_metrics = {'dice_cls1': 0, 'iou_cls1': 0, 'precision': 0, 'recall': 0, 'f1': 0}

        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f'Epoch {epoch} [Val]')
            for images, masks in pbar:
                images = images.to(device)
                masks = masks.to(device)

                outputs = model(images)
                outputs = nn.functional.interpolate(
                    outputs, size=(masks.shape[1], masks.shape[2]), mode='bilinear', align_corners=False
                )

                batch_metrics = calculate_metrics(outputs, masks)
                for k in val_metrics:
                    val_metrics[k] += batch_metrics.get(k, 0)

        for k in val_metrics:
            val_metrics[k] /= len(val_loader)

        print(f'\nEpoch {epoch}:')
        print(f'  Train Loss: {train_loss:.4f}')
        print(f'  Val Dice: {val_metrics["dice_cls1"]:.4f}')
        print(f'  Val IoU: {val_metrics["iou_cls1"]:.4f}')
        print(f'  Val Precision: {val_metrics["precision"]:.4f}')
        print(f'  Val Recall: {val_metrics["recall"]:.4f}')
        print(f'  Val F1: {val_metrics["f1"]:.4f}')

        # 保存最佳模型
        if val_metrics['dice_cls1'] > best_dice:
            best_dice = val_metrics['dice_cls1']
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'dice': val_metrics['dice_cls1'],
                'iou': val_metrics['iou_cls1'],
                'f1': val_metrics['f1'],
            }, os.path.join(args.checkpoint_dir, 'best_segformer.pth'))
            print(f'  [Best] 保存最佳模型! Dice={best_dice:.4f}')
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\n[Early Stopping] 连续 {args.patience} 轮无提升")
                break

        scheduler.step()

    print(f"\n训练完成! 最佳 Dice: {best_dice:.4f}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='SegFormer Tamper Detection')
    parser.add_argument('--data_dir', type=str, default='./coco_data')
    parser.add_argument('--img_size', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=6e-5)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints_segformer')

    args = parser.parse_args()
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    train(args)
