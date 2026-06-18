import json
import os


def merge_annotations(ann_files, output_json):
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_json), exist_ok=True)

    all_images = []
    all_annotations = []
    next_img_id = 1
    next_ann_id = 1
    categories = None
    for file_path in ann_files:
        with open(file_path, 'r') as f:
            data = json.load(f)
        if categories is None:
            categories = data.get('categories', [{"id": 1, "name": "tamper"}])
        old_to_new_img = {}
        for img in data['images']:
            old_id = img['id']
            new_id = next_img_id
            old_to_new_img[old_id] = new_id
            img['id'] = new_id
            all_images.append(img)
            next_img_id += 1
        for ann in data.get('annotations', []):
            ann['image_id'] = old_to_new_img[ann['image_id']]
            ann['id'] = next_ann_id
            all_annotations.append(ann)
            next_ann_id += 1
    merged = {
        "images": all_images,
        "annotations": all_annotations,
        "categories": categories
    }
    with open(output_json, 'w') as f:
        json.dump(merged, f, indent=2)
    print(f"合并完成，共 {len(all_images)} 张图像，{len(all_annotations)} 个标注。")


if __name__ == '__main__':
    ann_files = [
        r'D:\AAA\Graphical tampering detection\coco_dataset\train\annotations.json',
        r'D:\AAA\Graphical tampering detection\coco_dataset\val\annotations.json',
        r'D:\AAA\Graphical tampering detection\real_images\annotations.json'
    ]
    merge_annotations(ann_files, r'D:\AAA\Graphical tampering detection\coco_dataset_all\annotations.json')