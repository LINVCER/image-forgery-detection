import os
import json
import random
import shutil
from collections import defaultdict
from tqdm import tqdm


def resplit_dataset(ann_file, image_dir, output_dir, train_ratio=0.8, seed=42):
    random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    with open(ann_file, 'r') as f:
        coco = json.load(f)

    # 打乱图像顺序
    images = coco['images']
    random.shuffle(images)
    split_idx = int(len(images) * train_ratio)
    train_images = images[:split_idx]
    val_images = images[split_idx:]

    # 构建 image_id -> annotations 映射
    img_to_anns = defaultdict(list)
    for ann in coco['annotations']:
        img_to_anns[ann['image_id']].append(ann)

    # 为训练集和验证集生成标注
    train_anns = []
    val_anns = []
    for img in train_images:
        train_anns.extend(img_to_anns[img['id']])
    for img in val_images:
        val_anns.extend(img_to_anns[img['id']])

    # 重新分配 ID
    for idx, img in enumerate(train_images, start=1):
        img['id'] = idx
    for idx, img in enumerate(val_images, start=1):
        img['id'] = idx
    for idx, ann in enumerate(train_anns, start=1):
        ann['id'] = idx
    for idx, ann in enumerate(val_anns, start=1):
        ann['id'] = idx

    # 保存训练集
    train_coco = {
        "images": train_images,
        "annotations": train_anns,
        "categories": coco['categories']
    }
    val_coco = {
        "images": val_images,
        "annotations": val_anns,
        "categories": coco['categories']
    }

    train_dir = os.path.join(output_dir, 'train')
    val_dir = os.path.join(output_dir, 'val')
    os.makedirs(os.path.join(train_dir, 'images'), exist_ok=True)
    os.makedirs(os.path.join(val_dir, 'images'), exist_ok=True)

    # 复制图像
    print("复制训练集图像...")
    for img in tqdm(train_images):
        src = os.path.join(image_dir, img['file_name'])
        dst = os.path.join(train_dir, 'images', img['file_name'])
        shutil.copy2(src, dst)

    print("复制验证集图像...")
    for img in tqdm(val_images):
        src = os.path.join(image_dir, img['file_name'])
        dst = os.path.join(val_dir, 'images', img['file_name'])
        shutil.copy2(src, dst)

    # 保存标注
    with open(os.path.join(train_dir, 'annotations.json'), 'w') as f:
        json.dump(train_coco, f, indent=2)
    with open(os.path.join(val_dir, 'annotations.json'), 'w') as f:
        json.dump(val_coco, f, indent=2)

    print(f"训练集: {len(train_images)} 张图像, {len(train_anns)} 个标注")
    print(f"验证集: {len(val_images)} 张图像, {len(val_anns)} 个标注")


if __name__ == '__main__':
    resplit_dataset(
        ann_file=r'D:\AAA\Graphical tampering detection\coco_dataset_all\annotations.json',
        image_dir=r'D:\AAA\Graphical tampering detection\coco_data_all\images',
        output_dir=r'D:\AAA\Graphical tampering detection\coco_data',
        train_ratio=0.8
    )