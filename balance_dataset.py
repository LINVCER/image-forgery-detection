#!/usr/bin/env python3
"""
平衡数据集：负样本下采样到 1:1
Tamper: 6307
Normal: 6000 (从 9634 下采样)
"""

import json
import random

SEED = 42
random.seed(SEED)

def balance_dataset(ann_file):
    with open(ann_file, 'r') as f:
        data = json.load(f)

    images = data['images']
    annotations = data['annotations']

    # 找出有标注和无标注的图像
    annotated_ids = set(ann['image_id'] for ann in annotations)
    annotated_imgs = [img for img in images if img['id'] in annotated_ids]
    unannotated_imgs = [img for img in images if img['id'] not in annotated_ids]

    print(f'\n原始:')
    print(f'  有标注: {len(annotated_imgs)}')
    print(f'  无标注: {len(unannotated_imgs)}')

    # 下采样无标注图像到与有标注图像相同数量
    target_normal = len(annotated_imgs)
    if len(unannotated_imgs) > target_normal:
        unannotated_imgs = random.sample(unannotated_imgs, target_normal)

    print(f'下采样后:')
    print(f'  有标注: {len(annotated_imgs)}')
    print(f'  无标注: {len(unannotated_imgs)}')

    # 合并
    balanced_imgs = annotated_imgs + unannotated_imgs
    balanced_ids = set(img['id'] for img in balanced_imgs)
    balanced_anns = [ann for ann in annotations if ann['image_id'] in balanced_ids]

    # 更新数据
    data['images'] = balanced_imgs
    data['annotations'] = balanced_anns

    # 保存
    with open(ann_file, 'w') as f:
        json.dump(data, f, indent=2)

    print(f'最终:')
    print(f'  图像: {len(balanced_imgs)}')
    print(f'  标注: {len(balanced_anns)}')
    print(f'  比例: {len(annotated_imgs)}:{len(unannotated_imgs)} ≈ 1:1')

if __name__ == '__main__':
    print('=' * 60)
    print('  平衡训练集（负样本下采样）')
    print('=' * 60)

    balance_dataset('coco_data/train_new/annotations.json')

    print('\n✅ 完成！')
