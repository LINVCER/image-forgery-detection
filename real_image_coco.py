import os
import json
import cv2
from tqdm import tqdm

def create_coco_for_real_images(image_dir, output_json):
    images = []
    img_id = 1
    for filename in tqdm(os.listdir(image_dir)):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.tif')):
            img_path = os.path.join(image_dir, filename)
            img = cv2.imread(img_path)
            if img is None:
                continue
            h, w = img.shape[:2]
            images.append({
                "id": img_id,
                "file_name": filename,
                "height": h,
                "width": w
            })
            img_id += 1
    coco_data = {
        "images": images,
        "annotations": [],   # 无标注
        "categories": [{"id": 1, "name": "tamper"}]
    }
    with open(output_json, 'w') as f:
        json.dump(coco_data, f, indent=2)
    print(f"生成了 {len(images)} 张真实图像的 COCO 标注文件：{output_json}")

if __name__ == '__main__':
    create_coco_for_real_images(r'D:\AAA\Graphical tampering detection\real_images', 'real_images/annotations.json')