#!/usr/bin/env python3
"""
压缩数据集到 10,000 张
Tamper: 6,369
Normal: 3,631 (从 9,634 下采样)
总计: 10,000
"""

import json
import random

SEED = 42
random.seed(SEED)

def compress_dataset(ann_file, target_total=10000):
    with open(ann_file, 'r') as f:
        data = json.load(f)

    images = data['images']
    annotations = data['annotations']

    # 找出有标注和无标注的图像
    annotated_ids = set(ann['image_id'] for ann in annotations)
    annotated_imgs = [img for img in images if img['id'] in annotated_ids]
    unannotated_imgs = [img for img in images if img['id'] not in annotated_ids]

    print(f'原始:')
    print(f'  总图像: {len(images)}')
    print(f'  有标注: {len(annotated_imgs)}')
    print(f'  无标注: {len(unannotated_imgs)}')

    # 计算需要的无标注数量
    target_normal = target_total - len(annotated_imgs)
    if target_normal < 0:
        target_normal = 0

    if len(unannotated_imgs) > target_normal:
        unannotated_imgs = random.sample(unannotated_imgs, target_normal)

    print(f'压缩后:')
    print(f'  有标注: {len(annotated_imgs)}')
    print(f'  无标注: {len(unannotated_imgs)}')
    print(f'  总计: {len(annotated_imgs) + len(unannotated_imgs)}')

    # 合并
    compressed_imgs = annotated_imgs + unannotated_imgs
    compressed_ids = set(img['id'] for img in compressed_imgs)
    compressed_anns = [ann for ann in annotations if ann['image_id'] in compressed_ids]

    # 更新数据
    data['images'] = compressed_imgs
    data['annotations'] = compressed_anns

    # 保存
    with open(ann_file, 'w') as f:
        json.dump(data, f, indent=2)

    print(f'比例: {len(annotated_imgs)}:{len(unannotated_imgs)} ≈ 1.75:1')

if __name__ == '__main__':
    print('=' * 60)
    print('  压缩训练集到 10,000 张')
    print('=' * 60)

    compress_dataset('coco_data/train_new/annotations.json', target_total=10000)

    print('\n✅ 完成！')
