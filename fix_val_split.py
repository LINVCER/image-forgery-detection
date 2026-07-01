#!/usr/bin/env python3
"""
修复验证集：重新分层划分，确保 ID 一致
"""

import json
import random
import os
import shutil

SEED = 42
random.seed(SEED)

def rebuild_split(ann_file, img_dir, output_dir, ratio=0.1):
    """重新划分数据集"""
    print(f"\n处理 {ann_file}...")

    # 加载完整数据
    with open(ann_file, 'r') as f:
        data = json.load(f)

    images = data['images']
    annotations = data['annotations']

    # 按类别分组
    img_to_anns = {}
    for ann in annotations:
        img_id = ann['image_id']
        if img_id not in img_to_anns:
            img_to_anns[img_id] = []
        img_to_anns[img_id].append(ann)

    # 分类
    tamper_imgs = []
    normal_imgs = []

    for img in images:
        img_id = img['id']
        anns = img_to_anns.get(img_id, [])
        if len(anns) > 0:
            tamper_imgs.append(img)
        else:
            normal_imgs.append(img)

    print(f"  tamper: {len(tamper_imgs)}, normal: {len(normal_imgs)}")

    # 分层划分
    random.shuffle(tamper_imgs)
    random.shuffle(normal_imgs)

    tamper_val = tamper_imgs[:int(len(tamper_imgs) * ratio)]
    normal_val = normal_imgs[:int(len(normal_imgs) * ratio)]

    val_imgs = tamper_val + normal_val
    val_img_ids = set(img['id'] for img in val_imgs)
    val_anns = [ann for ann in annotations if ann['image_id'] in val_img_ids]

    # 创建输出目录
    os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'masks'), exist_ok=True)

    # 复制图像
    for img in val_imgs:
        src = os.path.join(img_dir, img['file_name'])
        dst = os.path.join(output_dir, 'images', img['file_name'])
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)

    # 保存标注
    val_data = {
        'images': val_imgs,
        'annotations': val_anns,
        'categories': data['categories']
    }
    with open(os.path.join(output_dir, 'annotations.json'), 'w') as f:
        json.dump(val_data, f, indent=2)

    print(f"  验证集: {len(val_imgs)} 张图像, {len(val_anns)} 个标注")

if __name__ == '__main__':
    print("=" * 60)
    print("  重新划分验证集和测试集")
    print("=" * 60)

    # 从训练集划分验证集和测试集
    rebuild_split(
        'coco_data/train_new/annotations.json',
        'coco_data/train_new/images',
        'coco_data/val_new',
        ratio=0.1
    )

    rebuild_split(
        'coco_data/train_new/annotations.json',
        'coco_data/train_new/images',
        'coco_data/test',
        ratio=0.1
    )

    print("\n✅ 完成！")
