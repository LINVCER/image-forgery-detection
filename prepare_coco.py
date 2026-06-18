import os
import json
import random
import shutil
import cv2
import numpy as np
from tqdm import tqdm
from pycocotools import mask as maskUtils

# ========== 配置 ==========
JSON_DIR = r"D:\AAA\Graphical tampering detection\train\image"          # 你的json和原图所在目录
OUTPUT_DIR = r"D:\AAA\Graphical tampering detection\coco_dataset" # 输出目录
TRAIN_RATIO = 0.8

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "train", "images"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "val", "images"), exist_ok=True)

CATEGORIES = [{"id": 1, "name": "tamper", "supercategory": "forgery"}]

json_files = [f for f in os.listdir(JSON_DIR) if f.endswith('.json')]
random.shuffle(json_files)
split_idx = int(len(json_files) * TRAIN_RATIO)
train_files = json_files[:split_idx]
val_files = json_files[split_idx:]

def convert(json_files, output_json_path, image_output_dir):
    coco_data = {"images": [], "annotations": [], "categories": CATEGORIES}
    ann_id = 1
    for img_id, json_file in enumerate(tqdm(json_files)):
        json_path = os.path.join(JSON_DIR, json_file)
        with open(json_path, 'r') as f:
            labelme_data = json.load(f)
        img_filename = labelme_data['imagePath']
        src_img_path = os.path.join(JSON_DIR, img_filename)
        if not os.path.exists(src_img_path):
            print(f"警告：图像不存在 {src_img_path}，跳过")
            continue
        dst_img_path = os.path.join(image_output_dir, img_filename)
        shutil.copy(src_img_path, dst_img_path)
        # 尝试使用PIL读取图像
        try:
            from PIL import Image
            img_pil = Image.open(src_img_path)
            img = np.array(img_pil)
            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            h, w = img.shape[:2]
            print(f"  成功读取图像，尺寸: {h}x{w}")
        except Exception as e:
            print(f"  错误：无法读取图像 {src_img_path}: {e}")
            continue
        coco_data["images"].append({
            "id": img_id + 1,
            "file_name": img_filename,
            "height": h,
            "width": w
        })
        for shape in labelme_data['shapes']:
            label = shape['label']
            if '-' in label:
                label = label.split('-')[0]
            if label not in ["tamper", "copy", "forged", "paste"]:
                continue   # 处理所有篡改相关的标签
            points = shape['points']
            pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
            x, y, w_box, h_box = cv2.boundingRect(pts)
            bbox = [x, y, w_box, h_box]
            area = float(w_box * h_box)
            coco_data["annotations"].append({
                "id": ann_id,
                "image_id": img_id + 1,
                "category_id": 1,
                "segmentation": [sum(points, [])],
                "bbox": bbox,
                "area": area,
                "iscrowd": 0
            })
            ann_id += 1
    with open(output_json_path, 'w') as f:
        json.dump(coco_data, f)

convert(train_files, os.path.join(OUTPUT_DIR, "train", "annotations.json"), os.path.join(OUTPUT_DIR, "train", "images"))
convert(val_files,   os.path.join(OUTPUT_DIR, "val", "annotations.json"),   os.path.join(OUTPUT_DIR, "val", "images"))
print("COCO数据集生成完毕！")