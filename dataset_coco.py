import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from pycocotools.coco import COCO
from PIL import Image
import numpy as np
import os


def collate_fn(batch):
    """将批次中的图像和目标分别打包成元组"""
    return tuple(zip(*batch))


class ForgeryCOCODataset(Dataset):
    """
    图像篡改 + AI生成检测数据集
    类别: 0=background, 1=tamper, 2=ai_gen
    """
    def __init__(self, root, annFile, is_train=True, use_cache=False):
        """
        Args:
            root: 图像根目录
            annFile: COCO 标注文件路径
            is_train: 是否为训练模式
            use_cache: 是否缓存标注信息
        """
        self.root = os.path.abspath(root)
        self.coco = COCO(annFile)
        self.ids = list(sorted(self.coco.imgs.keys()))
        self.is_train = is_train
        self.use_cache = use_cache

        # 类别映射（专注篡改检测）
        self.label_map = {
            1: 1,  # tamper -> tamper
        }
        self.num_classes = 2  # background + tamper

        # 预缓存标注
        if use_cache:
            self.cached_targets = {}
            for idx in range(len(self.ids)):
                self.cached_targets[idx] = self._load_target(idx)

        # 图像变换
        if is_train:
            self.transform = T.Compose([
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.2),
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                T.RandomGrayscale(p=0.1),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = T.Compose([
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

    def __len__(self):
        return len(self.ids)

    def _get_img_path(self, file_name):
        """获取图像完整路径"""
        # 直接拼接 root + file_name
        path = os.path.join(self.root, file_name)
        if os.path.exists(path):
            return path
        return None

    def _load_target(self, idx):
        """加载并处理标注"""
        img_id = self.ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        h, w = img_info['height'], img_info['width']

        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)

        boxes = []
        labels = []
        masks = []

        for ann in anns:
            orig_cat_id = ann['category_id']
            if orig_cat_id not in self.label_map:
                continue

            mapped_label = self.label_map[orig_cat_id]

            if mapped_label == 2:  # ai_gen: 整张图
                boxes.append([0, 0, w, h])
                labels.append(mapped_label)
                full_mask = np.ones((h, w), dtype=np.uint8)
                masks.append(full_mask)
            else:  # tamper
                x, y, w_, h_ = ann['bbox']
                x1 = max(0, x)
                y1 = max(0, y)
                x2 = min(w, x + w_)
                y2 = min(h, y + h_)
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2])
                    labels.append(mapped_label)
                    mask = self.coco.annToMask(ann)
                    masks.append(mask)

        if boxes:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            if masks:
                masks = np.stack(masks, axis=0)
                masks = torch.as_tensor(masks, dtype=torch.uint8)
            else:
                masks = torch.empty((0, h, w), dtype=torch.uint8)
            area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
            iscrowd = torch.zeros(len(boxes), dtype=torch.uint8)
        else:
            # 负样本
            boxes = torch.empty((0, 4), dtype=torch.float32)
            labels = torch.empty(0, dtype=torch.int64)
            masks = torch.empty((0, h, w), dtype=torch.uint8)
            area = torch.empty(0, dtype=torch.float32)
            iscrowd = torch.empty(0, dtype=torch.uint8)

        target = {
            'boxes': boxes,
            'labels': labels,
            'masks': masks,
            'image_id': torch.tensor([img_id]),
            'area': area,
            'iscrowd': iscrowd,
        }
        return target, (h, w)

    def __getitem__(self, idx):
        max_retries = 20
        for attempt in range(max_retries):
            try:
                img_id = self.ids[idx]
                img_info = self.coco.loadImgs(img_id)[0]
                file_name = img_info['file_name']

                img_path = self._get_img_path(file_name)
                if img_path is None or not os.path.exists(img_path):
                    idx = (idx + 1) % len(self)
                    continue

                # 使用 try-with 确保文件正确关闭
                with open(img_path, 'rb') as f:
                    img = Image.open(f)
                    img = img.copy()  # 复制图像数据，避免文件句柄问题

                if img is None:
                    idx = (idx + 1) % len(self)
                    continue

                img = img.convert('RGB')
                break
            except Exception as e:
                idx = (idx + 1) % len(self)
                continue
        else:
            # 如果重试次数用完，返回第一个有效样本
            for fallback_idx in range(min(100, len(self))):
                try:
                    img_id = self.ids[fallback_idx]
                    img_info = self.coco.loadImgs(img_id)[0]
                    img_path = self._get_img_path(img_info['file_name'])
                    if img_path and os.path.exists(img_path):
                        with open(img_path, 'rb') as f:
                            img = Image.open(f)
                            img = img.copy()
                        img = img.convert('RGB')
                        idx = fallback_idx
                        break
                except:
                    continue
            else:
                # 最终兜底：创建空白图像
                img = Image.new('RGB', (224, 224), (128, 128, 128))

        if self.use_cache:
            target, (h, w) = self.cached_targets[idx]
        else:
            target, (h, w) = self._load_target(idx)

        img = self.transform(img)
        return img, target


def get_coco_dataloaders(train_root, train_ann, val_root, val_ann, batch_size=2, num_workers=4, use_cache=True):
    """
    获取 COCO 格式数据加载器（优化版）

    Args:
        num_workers: 数据加载进程数，建议 CPU核心数-2
        其他参数见原函数
    """
    print("初始化训练集...")
    train_dataset = ForgeryCOCODataset(train_root, train_ann, is_train=True, use_cache=use_cache)
    print("初始化验证集...")
    val_dataset = ForgeryCOCODataset(val_root, val_ann, is_train=False, use_cache=use_cache)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=True if num_workers > 0 else False,  # 保持 worker 进程
        prefetch_factor=4 if num_workers > 0 else None,  # 预取 4 个 batch
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=4 if num_workers > 0 else None
    )
    print(f"训练集: {len(train_dataset)} 张 (batch数: {len(train_loader)})")
    print(f"验证集: {len(val_dataset)} 张 (batch数: {len(val_loader)})")
    print(f"DataLoader 配置: num_workers={num_workers}, persistent_workers=True, prefetch_factor=4")
    return train_loader, val_loader
