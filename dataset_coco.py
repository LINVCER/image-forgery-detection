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
    def __init__(self, root, annFile, is_train=True, use_cache=False):
        """
        Args:
            root: 图像根目录
            annFile: COCO 标注文件路径
            is_train: 是否为训练模式（决定是否应用数据增强）
            use_cache: 是否缓存标注信息（减少磁盘IO，适合小数据集）
        """
        self.root = root
        self.coco = COCO(annFile)
        self.ids = list(sorted(self.coco.imgs.keys()))
        self.is_train = is_train
        self.use_cache = use_cache

        # 预缓存标注（可选，加速访问）
        if use_cache:
            self.cached_targets = {}
            for idx in range(len(self.ids)):
                self.cached_targets[idx] = self._load_target(idx)

        # 图像变换
        if is_train:
            # 增加随机翻转（不影响坐标），并优化 ColorJitter 参数
            self.transform = T.Compose([
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
                T.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 1.0)),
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

    def _load_target(self, idx):
        """加载并处理标注（可被缓存）"""
        img_id = self.ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        h, w = img_info['height'], img_info['width']

        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)

        boxes = []
        labels = []
        masks = []
        for ann in anns:
            x, y, w_, h_ = ann['bbox']
            # 确保边界框坐标有效（非负且不超出图像边界）
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(w, x + w_)
            y2 = min(h, y + h_)
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])
                labels.append(ann['category_id'])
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
        return target, (h, w)  # 返回目标及图像尺寸

    def __getitem__(self, idx):
        # 获取图像路径
        img_id = self.ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = os.path.join(self.root, img_info['file_name'])
        img = Image.open(img_path).convert('RGB')

        # 获取标注（从缓存或实时加载）
        if self.use_cache:
            target, (h, w) = self.cached_targets[idx]
        else:
            target, (h, w) = self._load_target(idx)

        # 图像变换
        img = self.transform(img)
        return img, target


def get_coco_dataloaders(train_root, train_ann, val_root, val_ann, batch_size=2, num_workers=0, use_cache=True):
    """
    获取 COCO 格式数据加载器
    Args:
        use_cache: 是否缓存标注（对于小数据集可加速，大数据集建议 False）
    """
    train_dataset = ForgeryCOCODataset(train_root, train_ann, is_train=True, use_cache=use_cache)
    val_dataset = ForgeryCOCODataset(val_root, val_ann, is_train=False, use_cache=use_cache)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True if torch.cuda.is_available() else False  # 加速 GPU 传输
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True if torch.cuda.is_available() else False
    )
    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")
    return train_loader, val_loader