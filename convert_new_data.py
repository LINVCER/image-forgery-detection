import os
import json
import cv2
import numpy as np
from tqdm import tqdm


def convert_labelme_to_coco(image_dir, json_dir, output_json, target_labels=None):
    """
    将 LabelMe 标注转换为 COCO 格式
    target_labels: 列表，包含所有表示篡改区域的标签，默认 ['tamper']
    """
    if target_labels is None:
        target_labels = ['ai', 'paste', 'Splicing', 'copy']  # 可根据实际情况修改
    os.makedirs(os.path.dirname(output_json), exist_ok=True)

    coco_data = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "tamper", "supercategory": "forgery"}]
    }
    ann_id = 1
    json_files = [f for f in os.listdir(json_dir) if f.endswith('.json')]
    for img_id, json_file in enumerate(tqdm(json_files), start=1):
        json_path = os.path.join(json_dir, json_file)
        with open(json_path, 'r') as f:
            labelme_data = json.load(f)

        # 获取图像路径
        img_filename = labelme_data.get('imagePath', os.path.splitext(json_file)[0] + '.jpg')
        src_img_path = os.path.join(image_dir, img_filename)
        if not os.path.exists(src_img_path):
            # 尝试常见扩展名
            found = False
            for ext in ['.png', '.jpg', '.jpeg', '.tif']:
                candidate = os.path.join(image_dir, os.path.splitext(img_filename)[0] + ext)
                if os.path.exists(candidate):
                    src_img_path = candidate
                    img_filename = os.path.basename(candidate)
                    found = True
                    break
            if not found:
                print(f"警告：图像不存在 {src_img_path}，跳过 JSON {json_file}")
                continue

        img = cv2.imread(src_img_path)
        if img is None:
            print(f"无法读取图像 {src_img_path}，跳过 JSON {json_file}")
            continue

        h, w = img.shape[:2]
        coco_data["images"].append({
            "id": img_id,
            "file_name": img_filename,
            "height": h,
            "width": w
        })

        # 处理每个标注形状
        for shape in labelme_data.get('shapes', []):
            label = shape['label']
            # 去除实例编号（如 tamper-1 -> tamper）
            base_label = label.split('-')[0] if '-' in label else label
            if base_label not in target_labels:
                # 打印未知标签，便于调试
                if base_label not in target_labels:
                    print(f"警告：未知标签 '{base_label}'，跳过 (来自 {json_file})")
                continue
            points = shape['points']
            if len(points) < 3:
                print(f"警告：多边形点数不足，跳过 (来自 {json_file})")
                continue
            segmentation = [sum(points, [])]
            pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
            x, y, wb, hb = cv2.boundingRect(pts)
            bbox = [x, y, wb, hb]
            area = float(wb * hb)
            coco_data["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": 1,
                "segmentation": segmentation,
                "bbox": bbox,
                "area": area,
                "iscrowd": 0
            })
            ann_id += 1

    with open(output_json, 'w') as f:
        json.dump(coco_data, f)
    print(f"转换完成！共 {len(coco_data['images'])} 张图像，{len(coco_data['annotations'])} 个标注。")



if __name__ == '__main__':
    convert_labelme_to_coco(
        image_dir=r'D:\AAA\Graphical tampering detection\nwe_data\images',
        json_dir=r'D:\AAA\Graphical tampering detection\nwe_data\jsons',
        output_json=r'D:\AAA\Graphical tampering detection\new_coco\annotations.json'
    )