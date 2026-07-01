#!/usr/bin/env python3
"""
将 AI 生成图像数据集转换为 COCO 格式
类别: ai_gen (AI生成)
"""

import os
import json
import cv2
from tqdm import tqdm

# 配置
AI_DATA_DIR = r'D:\AAA\image_data\imagenet_ai_0419_sdv4'
OUTPUT_DIR = r'D:\AAA\Graphical tampering detection\coco_data\train'
OUTPUT_ANN = os.path.join(OUTPUT_DIR, 'annotations.json')

# 新类别 ID
# 原有: 1=tamper, 2=Copy-Move, 3=Removal
# 新增: 4=ai_gen
AI_GEN_CATEGORY_ID = 4

def convert_ai_to_coco():
    print("=" * 60)
    print("  转换 AI 生成图像数据集到 COCO 格式")
    print("=" * 60)
    print()

    # 加载现有标注
    with open(OUTPUT_ANN, 'r', encoding='utf-8') as f:
        coco_data = json.load(f)

    # 确保类别存在
    existing_cat_ids = [c['id'] for c in coco_data.get('categories', [])]
    if AI_GEN_CATEGORY_ID not in existing_cat_ids:
        coco_data['categories'].append({
            'id': AI_GEN_CATEGORY_ID,
            'name': 'ai_gen',
            'supercategory': 'forgery'
        })
        print(f"  添加新类别: ai_gen (ID={AI_GEN_CATEGORY_ID})")

    # 获取最大 ID
    max_img_id = max([img['id'] for img in coco_data.get('images', [{'id': 0}])]) if coco_data.get('images') else 0
    max_ann_id = max([ann['id'] for ann in coco_data.get('annotations', [{'id': 0}])]) if coco_data.get('annotations') else 0

    # 处理 AI 生成图像
    ai_dir = os.path.join(AI_DATA_DIR, 'ai')
    ai_files = [f for f in os.listdir(ai_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

    print(f"  找到 {len(ai_files)} 张 AI 生成图像")
    print(f"  正在转换并复制...")

    new_images = []
    new_anns = []

    for img_file in tqdm(ai_files, desc="  转换 AI 图像"):
        src_path = os.path.join(ai_dir, img_file)
        try:
            img = cv2.imread(src_path)
            if img is None:
                continue
            h, w = img.shape[:2]
        except:
            continue

        max_img_id += 1
        dst_filename = f'ai_gen_{max_img_id}.jpg'
        dst_path = os.path.join(OUTPUT_DIR, 'images', dst_filename)

        # 保存图像（统一为 jpg）
        cv2.imwrite(dst_path, img)

        new_images.append({
            'id': max_img_id,
            'file_name': dst_filename,
            'width': w,
            'height': h
        })

        # AI 生成图像的标注：整张图都是 AI 生成的
        max_ann_id += 1
        new_anns.append({
            'id': max_ann_id,
            'image_id': max_img_id,
            'category_id': AI_GEN_CATEGORY_ID,
            'segmentation': [[0, 0, w, 0, w, h, 0, h]],  # 整张图
            'bbox': [0, 0, w, h],
            'area': float(w * h),
            'iscrowd': 0
        })

    # 添加一些自然图像作为负样本（无标注）
    nature_dir = os.path.join(AI_DATA_DIR, 'nature')
    nature_files = [f for f in os.listdir(nature_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

    print(f"\n  找到 {len(nature_files)} 张自然图像（作为负样本）")
    print(f"  随机选取 2000 张添加到数据集...")

    import random
    random.seed(42)
    selected_nature = random.sample(nature_files, min(2000, len(nature_files)))

    for img_file in tqdm(selected_nature, desc="  转换自然图像"):
        src_path = os.path.join(nature_dir, img_file)
        try:
            img = cv2.imread(src_path)
            if img is None:
                continue
            h, w = img.shape[:2]
        except:
            continue

        max_img_id += 1
        dst_filename = f'nature_{max_img_id}.jpg'
        dst_path = os.path.join(OUTPUT_DIR, 'images', dst_filename)

        cv2.imwrite(dst_path, img)

        new_images.append({
            'id': max_img_id,
            'file_name': dst_filename,
            'width': w,
            'height': h
        })
        # 自然图像无标注（负样本）

    # 合并到现有数据
    coco_data['images'].extend(new_images)
    coco_data['annotations'].extend(new_anns)

    # 保存
    with open(OUTPUT_ANN, 'w', encoding='utf-8') as f:
        json.dump(coco_data, f, ensure_ascii=False)

    print()
    print("=" * 60)
    print(f"  完成！新增 {len(new_images)} 张图像，{len(new_anns)} 个标注")
    print(f"  数据集总计: {len(coco_data['images'])} 张图像")
    print(f"  标注总计: {len(coco_data['annotations'])} 个")
    print("=" * 60)

    # 显示类别统计
    print()
    print("  类别分布:")
    cat_counts = {}
    for ann in coco_data['annotations']:
        cat_id = ann['category_id']
        cat_counts[cat_id] = cat_counts.get(cat_id, 0) + 1
    for cat in coco_data['categories']:
        count = cat_counts.get(cat['id'], 0)
        print(f"    {cat['name']}: {count} 个标注")

if __name__ == '__main__':
    convert_ai_to_coco()
