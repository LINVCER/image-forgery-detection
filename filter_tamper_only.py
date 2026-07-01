#!/usr/bin/env python3
"""
过滤数据集，只保留篡改检测（移除 ai_gen 类别）
类别: 0=background, 1=tamper
"""

import json
import os

# 配置
TRAIN_ANN = 'coco_data/train_new/annotations.json'
VAL_ANN = 'coco_data/val_new/annotations.json'
TEST_ANN = 'coco_data/test/annotations.json'

def filter_annotations(ann_file, output_file):
    """过滤标注，只保留 tamper 类别"""
    with open(ann_file, 'r') as f:
        data = json.load(f)

    images = data['images']
    annotations = data['annotations']

    # 只保留 tamper 类别 (category_id=1)
    filtered_anns = [ann for ann in annotations if ann['category_id'] == 1]

    # 更新类别
    categories = [{"id": 1, "name": "tamper", "supercategory": "forgery"}]

    # 统计
    print(f"\n{ann_file}:")
    print(f"  原始图像: {len(images)}")
    print(f"  原始标注: {len(annotations)}")
    print(f"  过滤后标注: {len(filtered_anns)}")

    # 统计类别分布
    cat_counts = {}
    for ann in filtered_anns:
        cid = ann['category_id']
        cat_counts[cid] = cat_counts.get(cid, 0) + 1
    print(f"  tamper: {cat_counts.get(1, 0)}")

    # 保存
    filtered_data = {
        'images': images,
        'annotations': filtered_anns,
        'categories': categories
    }

    with open(output_file, 'w') as f:
        json.dump(filtered_data, f, indent=2)

    print(f"  已保存: {output_file}")

if __name__ == '__main__':
    print("=" * 60)
    print("  过滤数据集：只保留篡改检测")
    print("=" * 60)

    # 过滤训练集
    filter_annotations(TRAIN_ANN, TRAIN_ANN)

    # 过滤验证集
    filter_annotations(VAL_ANN, VAL_ANN)

    # 过滤测试集
    filter_annotations(TEST_ANN, TEST_ANN)

    print("\n✅ 过滤完成！")
    print("类别: 0=background, 1=tamper")
