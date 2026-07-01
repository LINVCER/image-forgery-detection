import os
import json
import random
import numpy as np
import cv2
from PIL import Image
from pycocotools.coco import COCO
from tqdm import tqdm
import time

def generate_offline_data(num_synthetic=5000, num_negative=3000):
    print("Loading Original COCO (train2017)...")
    real_img_dir = r'D:\AAA\train_data\train2017'
    real_ann_file = r'D:\AAA\train_data\annotations\instances_train2017.json'
    real_coco = COCO(real_ann_file)

    # 只保留实际存在的图片ID
    import os
    existing_files = set(os.listdir(real_img_dir))
    real_ids = [img_id for img_id, img_info in real_coco.imgs.items()
                if img_info['file_name'] in existing_files]
    print(f"  实际可用图片: {len(real_ids)} / {len(real_coco.imgs)}")
    
    print("Loading Existing Tampering Data...")
    target_img_dir = r'D:\AAA\Graphical tampering detection\coco_data\train\images'
    target_ann_file = r'D:\AAA\Graphical tampering detection\coco_data\train\annotations.json'
    
    with open(target_ann_file, 'r', encoding='utf-8') as f:
        target_data = json.load(f)
        
    # Find max IDs to avoid collision
    max_img_id = max([img['id'] for img in target_data.get('images', [{'id':0}])])
    max_ann_id = max([ann['id'] for ann in target_data.get('annotations', [{'id':0}])])
    
    # Check Categories
    cats = target_data.get('categories', [])
    cat_ids = [c['id'] for c in cats]
    for cid, cname in [(1, 'Splicing'), (2, 'Copy-Move'), (3, 'Removal')]:
        if cid not in cat_ids:
            cats.append({'id': cid, 'name': cname, 'supercategory': 'tamper'})
    target_data['categories'] = cats
    
    print(f"Generating {num_synthetic} synthetic Splicing images...")
    new_images = []
    new_anns = []
    
    for i in tqdm(range(num_synthetic)):
        bg_id = random.choice(real_ids)
        bg_info = real_coco.loadImgs(bg_id)[0]
        bg_path = os.path.join(real_img_dir, bg_info['file_name'])
        
        # Find a foreground object
        for _ in range(10):
            fg_id = random.choice(real_ids)
            ann_ids = real_coco.getAnnIds(imgIds=fg_id)
            if ann_ids:
                fg_ann = random.choice(real_coco.loadAnns(ann_ids))
                if fg_ann['area'] > 1500 and 'segmentation' in fg_ann and fg_ann['segmentation']:
                    break
        else:
            continue
            
        fg_info = real_coco.loadImgs(fg_id)[0]
        fg_path = os.path.join(real_img_dir, fg_info['file_name'])
        
        try:
            bg_img = cv2.imread(bg_path)
            fg_img = cv2.imread(fg_path)
            if bg_img is None or fg_img is None: continue
        except:
            continue
            
        bg_h, bg_w = bg_img.shape[:2]
        fg_mask = real_coco.annToMask(fg_ann)
        
        y_indices, x_indices = np.where(fg_mask > 0)
        if len(y_indices) == 0: continue
        y_min, y_max = y_indices.min(), y_indices.max()
        x_min, x_max = x_indices.min(), x_indices.max()
        
        obj_mask = fg_mask[y_min:y_max+1, x_min:x_max+1]
        obj_img = fg_img[y_min:y_max+1, x_min:x_max+1]
        
        obj_h, obj_w = obj_mask.shape
        scale = min(1.0, min(bg_h / (obj_h+1), bg_w / (obj_w+1)) * random.uniform(0.4, 0.9))
        if scale < 1.0:
            new_w, new_h = int(obj_w * scale), int(obj_h * scale)
            if new_w <= 0 or new_h <= 0: continue
            obj_img = cv2.resize(obj_img, (new_w, new_h))
            obj_mask = cv2.resize(obj_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            obj_h, obj_w = new_h, new_w
            
        paste_x = random.randint(0, bg_w - obj_w - 1)
        paste_y = random.randint(0, bg_h - obj_h - 1)
        
        roi = bg_img[paste_y:paste_y+obj_h, paste_x:paste_x+obj_w]
        obj_mask_3d = np.expand_dims(obj_mask, axis=-1)
        blended = np.where(obj_mask_3d > 0, obj_img, roi)
        
        if random.random() > 0.5:
            try:
                blended = cv2.GaussianBlur(blended, (3, 3), 0)
            except:
                pass
            
        bg_img[paste_y:paste_y+obj_h, paste_x:paste_x+obj_w] = blended
        
        max_img_id += 1
        max_ann_id += 1
        
        file_name = f'synthetic_splice_{max_img_id}.jpg'
        out_path = os.path.join(target_img_dir, file_name)
        cv2.imwrite(out_path, bg_img)
        
        new_images.append({
            'id': max_img_id,
            'file_name': file_name,
            'width': bg_w,
            'height': bg_h
        })
        
        # Convert mask back to polygons for pycocotools
        contours, _ = cv2.findContours(obj_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        segmentation = []
        for contour in contours:
            contour = contour.flatten().tolist()
            if len(contour) >= 6:
                # Add offset
                contour = [c + paste_x if i % 2 == 0 else c + paste_y for i, c in enumerate(contour)]
                segmentation.append(contour)
                
        if len(segmentation) > 0:
            new_anns.append({
                'id': max_ann_id,
                'image_id': max_img_id,
                'category_id': 1, # Splicing
                'segmentation': segmentation,
                'area': float(obj_w * obj_h),
                'bbox': [paste_x, paste_y, obj_w, obj_h],
                'iscrowd': 0
            })
            
    print(f"Generating {num_negative} Hard Negative images (pure natural, no annotations)...")
    for i in tqdm(range(num_negative)):
        bg_id = random.choice(real_ids)
        bg_info = real_coco.loadImgs(bg_id)[0]
        bg_path = os.path.join(real_img_dir, bg_info['file_name'])
        
        try:
            bg_img = cv2.imread(bg_path)
            if bg_img is None: continue
        except: continue
        
        bg_h, bg_w = bg_img.shape[:2]
        max_img_id += 1
        
        file_name = f'hard_negative_{max_img_id}.jpg'
        out_path = os.path.join(target_img_dir, file_name)
        cv2.imwrite(out_path, bg_img)
        
        new_images.append({
            'id': max_img_id,
            'file_name': file_name,
            'width': bg_w,
            'height': bg_h
        })
        # Note: We deliberately do NOT append any annotations for these negative samples!
        
    # Append to existing json
    target_data['images'].extend(new_images)
    target_data.setdefault('annotations', []).extend(new_anns)
    
    with open(target_ann_file, 'w', encoding='utf-8') as f:
        json.dump(target_data, f)
        
    print(f"✅ Success! Added {len(new_images)} images and {len(new_anns)} annotations.")
    print(f"Total dataset now has {len(target_data['images'])} images.")

if __name__ == '__main__':
    generate_offline_data()
