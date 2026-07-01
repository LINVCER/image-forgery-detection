#!/usr/bin/env python3
"""
从 COCO 标注生成二值 Mask（SegFormer 专用）
修复版：增加类别过滤、统计、可视化检查
"""

import os
import json
import cv2
import numpy as np
from pycocotools.coco import COCO
from tqdm import tqdm
import random

# 配置
TAMPER_CATEGORY_ID = 1  # 只保留 tamper 类别

def generate_masks(ann_file, img_dir, mask_dir):
    """从 COCO 标注生成二值 mask"""
    os.makedirs(mask_dir, exist_ok=True)

    coco = COCO(ann_file)

    # 统计
    total_pixels = 0
    tamper_pixels = 0
    empty_count = 0
    processed = 0

    print(f"处理 {len(coco.imgs)} 张图像...")

    for img_id in tqdm(coco.imgs):
        info = coco.loadImgs(img_id)[0]
        h, w = info['height'], info['width']

        # 创建空白 mask
        mask = np.zeros((h, w), dtype=np.uint8)

        # 获取该图像的所有标注
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)

        has_tamper = False
        for ann in anns:
            # 只保留 tamper 类别
            if ann['category_id'] != TAMPER_CATEGORY_ID:
                continue

            m = coco.annToMask(ann)
            mask[m > 0] = 255  # 使用 255 便于查看
            has_tamper = True

        # 统计
        total_pixels += mask.size
        tamper_pixels += np.sum(mask > 0)
        if not has_tamper:
            empty_count += 1

        # 保存 mask
        mask_filename = info['file_name'].replace('.jpg', '.png').replace('.jpeg', '.png')
        mask_path = os.path.join(mask_dir, mask_filename)
        cv2.imwrite(mask_path, mask)
        processed += 1

    # 输出统计
    print(f"\n{'='*60}")
    print(f"  统计结果")
    print(f"{'='*60}")
    print(f"  处理图像: {processed}")
    print(f"  空 Mask (正常图像): {empty_count}")
    print(f"  有篡改 Mask: {processed - empty_count}")
    print(f"  总像素: {total_pixels:,}")
    print(f"  篡改像素: {tamper_pixels:,}")
    if total_pixels > 0:
        ratio = tamper_pixels / total_pixels * 100
        print(f"  篡改像素占比: {ratio:.2f}%")
        print(f"  背景像素占比: {100-ratio:.2f}%")

    return {
        'total': processed,
        'empty': empty_count,
        'tamper': processed - empty_count,
        'tamper_ratio': tamper_pixels / total_pixels if total_pixels > 0 else 0
    }


def visualize_samples(img_dir, mask_dir, output_dir, num_samples=20):
    """可视化检查：原图 + Mask 覆盖"""
    os.makedirs(output_dir, exist_ok=True)

    # 获取有 mask 的图像
    mask_files = [f for f in os.listdir(mask_dir) if f.endswith('.png')]
    mask_files_with_tamper = []

    for mf in mask_files:
        mask_path = os.path.join(mask_dir, mf)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is not None and np.sum(mask > 0) > 0:
            mask_files_with_tamper.append(mf)

    print(f"\n找到 {len(mask_files_with_tamper)} 张有篡改的图像")

    # 随机抽取
    if len(mask_files_with_tamper) > num_samples:
        samples = random.sample(mask_files_with_tamper, num_samples)
    else:
        samples = mask_files_with_tamper

    for mf in tqdm(samples, desc="可视化"):
        # 加载 mask
        mask_path = os.path.join(mask_dir, mf)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # 加载原图（尝试多种扩展名）
        base = os.path.splitext(mf)[0]
        img_path = None
        for ext in ['.jpg', '.jpeg', '.png']:
            candidate = os.path.join(img_dir, base + ext)
            if os.path.exists(candidate):
                img_path = candidate
                break

        if img_path is None:
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue

        # 验证尺寸
        assert mask.shape == (img.shape[0], img.shape[1]), \
            f"尺寸不匹配: mask={mask.shape}, img={img.shape[:2]}"

        # 验证 mask 值
        assert mask.max() in [0, 255], \
            f"Mask 值异常: max={mask.max()}"

        # 创建覆盖图
        overlay = img.copy()
        mask_bool = mask > 127
        overlay[mask_bool] = (overlay[mask_bool] * 0.5 + np.array([0, 0, 255]) * 0.5).astype(np.uint8)

        # 保存
        out_path = os.path.join(output_dir, f"check_{mf}")
        cv2.imwrite(out_path, overlay)

    print(f"✅ 可视化结果保存到: {output_dir}")


if __name__ == '__main__':
    print("=" * 60)
    print("  生成二值 Mask（SegFormer 专用，修复版）")
    print("=" * 60)

    # 训练集
    print("\n[1/3] 训练集")
    train_stats = generate_masks(
        'coco_data/train_new/annotations.json',
        'coco_data/train_new/images',
        'coco_data/train_new/masks'
    )

    # 验证集（图像在 val/images，mask 在 val_new/masks）
    print("\n[2/3] 验证集")
    val_stats = generate_masks(
        'coco_data/val_new/annotations.json',
        'coco_data/val/images',
        'coco_data/val_new/masks'
    )

    # 测试集（图像在 test/images，mask 在 test/masks）
    print("\n[3/3] 测试集")
    test_stats = generate_masks(
        'coco_data/test/annotations.json',
        'coco_data/test/images',
        'coco_data/test/masks'
    )

    # 汇总
    print("\n" + "=" * 60)
    print("  汇总")
    print("=" * 60)
    print(f"  Train: {train_stats['total']} 张, 篡改占比 {train_stats['tamper_ratio']*100:.2f}%")
    print(f"  Val:   {val_stats['total']} 张, 篡改占比 {val_stats['tamper_ratio']*100:.2f}%")
    print(f"  Test:  {test_stats['total']} 张, 篡改占比 {test_stats['tamper_ratio']*100:.2f}%")

    # 可视化检查
    print("\n[可视化检查]")
    visualize_samples('coco_data/train_new/images', 'coco_data/train_new/masks', 'coco_data/visual_check', num_samples=20)

    print("\n✅ 全部完成！")
