import os
import sys
import io
import base64
import threading
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from flask import Flask, request, jsonify, render_template_string
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode
import webview

# ---------- 资源路径辅助函数 ----------
def resource_path(relative_path):
    if getattr(sys, 'frozen', False):
        base_path = sys._MEIPASS
    else:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

def get_model_path():
    if getattr(sys, 'frozen', False):
        base_dir = os.path.dirname(sys.executable)
        candidate = os.path.join(base_dir, 'checkpoints_maskrcnn', 'best_model.pth')
        if os.path.exists(candidate):
            return candidate
        internal_path = resource_path('checkpoints_maskrcnn/best_model.pth')
        if os.path.exists(internal_path):
            return internal_path
    return r'D:\AAA\05\best_model.pth'

# ============================================================
# AIGC 模型网络结构 (从 image_nious 移植)
# ============================================================
def get_srm_kernels() -> torch.Tensor:
    kernel1 = np.array([
        [0, 0, 0, 0, 0],
        [0, -1, 2, -1, 0],
        [0, 2, -4, 2, 0],
        [0, -1, 2, -1, 0],
        [0, 0, 0, 0, 0],
    ], dtype=np.float32)

    kernel2 = np.array([
        [-1, 2, -2, 2, -1],
        [2, -6, 8, -6, 2],
        [-2, 8, -12, 8, -2],
        [2, -6, 8, -6, 2],
        [-1, 2, -2, 2, -1],
    ], dtype=np.float32)

    kernel3 = np.array([
        [0, 0, 1, 0, 0],
        [0, -1, 2, -1, 0],
        [1, 2, -6, 2, 1],
        [0, -1, 2, -1, 0],
        [0, 0, 1, 0, 0],
    ], dtype=np.float32)

    kernels = np.stack([kernel1, kernel2, kernel3])
    return torch.from_numpy(kernels).unsqueeze(1)

class SRMFilter(nn.Module):
    def __init__(self):
        super().__init__()
        kernels = get_srm_kernels()
        self.register_buffer("kernels", kernels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C = x.shape[1]
        residuals = []
        for i in range(C):
            channel = x[:, i:i+1, :, :]
            for k in range(len(self.kernels)):
                kernel = self.kernels[k:k+1]
                res = F.conv2d(channel, kernel, padding=2)
                residuals.append(res)
        return torch.cat(residuals, dim=1)

class FFTBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x).squeeze(-1).squeeze(-1)

class DualBranchCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.srm = SRMFilter()
        self.rgb_branch = nn.Sequential(
            nn.Conv2d(12, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fft_branch = FFTBranch()
        self.classifier = nn.Sequential(
            nn.Linear(128 + 64, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    @staticmethod
    def compute_fft_features(x: torch.Tensor) -> torch.Tensor:
        gray = 0.2989 * x[:, 0] + 0.5870 * x[:, 1] + 0.1140 * x[:, 2]
        fft = torch.fft.fft2(gray)
        magnitude = torch.log(torch.abs(fft) + 1e-8)
        return magnitude.unsqueeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rgb_residuals = self.srm(x)
        combined = torch.cat([x, rgb_residuals], dim=1)
        rgb_feat = self.rgb_branch(combined).squeeze(-1).squeeze(-1)

        fft_input = self.compute_fft_features(x)
        fft_feat = self.fft_branch(fft_input)

        fused = torch.cat([rgb_feat, fft_feat], dim=1)
        logit = self.classifier(fused).squeeze(-1)
        return logit

class HighFreqCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.srm = SRMFilter()
        self.conv1 = nn.Sequential(
            nn.Conv2d(12, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.AdaptiveAvgPool2d(1)
        )
        self.classifier = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rgb_residuals = self.srm(x)
        combined = torch.cat([x, rgb_residuals], dim=1)
        feat = self.conv1(combined)
        feat = self.conv2(feat)
        feat = self.conv3(feat).squeeze(-1).squeeze(-1)
        logit = self.classifier(feat).squeeze(-1)
        return logit

class AIGCDetector:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self.is_loaded = False
        self._transform = T.Compose([
            T.Resize(512, interpolation=InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def load_model(self, ckpt_path):
        if not os.path.exists(ckpt_path):
            print(f"[ERROR] SegFormer Checkpoint not found: {ckpt_path}")
            return False
        try:
            from torchvision.models import resnet50

            class SegNet(nn.Module):
                def __init__(self):
                    super().__init__()
                    resnet = resnet50(pretrained=False)
                    self.encoder = nn.Sequential(*list(resnet.children())[:-2])
                    self.decoder = nn.Sequential(
                        nn.Conv2d(2048, 512, 3, padding=1),
                        nn.BatchNorm2d(512), nn.ReLU(),
                        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                        nn.Conv2d(512, 256, 3, padding=1),
                        nn.BatchNorm2d(256), nn.ReLU(),
                        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                        nn.Conv2d(256, 128, 3, padding=1),
                        nn.BatchNorm2d(128), nn.ReLU(),
                        nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True),
                        nn.Conv2d(128, 2, 1),
                    )

                def forward(self, x):
                    x = self.encoder(x)
                    x = self.decoder(x)
                    return x

            model = SegNet()
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            model.load_state_dict(ckpt['model_state_dict'])
            model.to(self.device)
            model.eval()
            self._model = model
            self.is_loaded = True
            print("[OK] SegFormer AIGC Model loaded")
            return True
        except Exception as e:
            print(f"[ERROR] AIGC model load failed: {e}")
            return False

    def detect(self, image: Image.Image):
        if not self.is_loaded:
            return {"success": False, "error": "AIGC model not loaded"}
        img = image.convert("RGB")
        orig_w, orig_h = img.size
        x = self._transform(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            output = self._model(x)  # (1, 2, H, W)
            pred = output.argmax(dim=1).squeeze().cpu().numpy()  # (H, W)
        # 将预测 mask 缩放回原图尺寸
        mask_resized = cv2.resize(pred.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        tamper_ratio = float(mask_resized.sum()) / (orig_w * orig_h)
        return {
            "success": True,
            "is_aigc": tamper_ratio > 0.01,
            "aigc_probability": min(tamper_ratio * 10, 0.99),
            "mask": mask_resized,
        }


app = Flask(__name__)

class ForgeryDetector:
    def __init__(self):
        self.model = None
        self.device = None
        self.is_loaded = False

    def load_model(self, checkpoint_path):
        if not os.path.exists(checkpoint_path):
            print(f"[ERROR] Checkpoint not found: {checkpoint_path}")
            return False
        try:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            print(f"[INFO] Using device: {self.device}")

            model = maskrcnn_resnet50_fpn(pretrained=False)
            num_classes = 2  # Background + Tamper
            in_features = model.roi_heads.box_predictor.cls_score.in_features
            model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
            in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
            model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)

            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            else:
                model.load_state_dict(checkpoint, strict=False)
            model.to(self.device)
            model.eval()

            self.model = model
            self.is_loaded = True
            print("[OK] Model loaded")
            return True
        except Exception as e:
            print(f"[ERROR] {e}")
            return False

    def frequency_anomaly(self, image_np):
        gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude = np.log(np.abs(fshift) + 1)
        norm = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, mask = cv2.threshold(norm, 180, 255, cv2.THRESH_BINARY)
        return mask.astype(bool)

    def noise_inconsistency(self, image_np):
        gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (5,5), 0)
        noise = cv2.absdiff(gray, blur)
        noise = cv2.normalize(noise, None, 0, 255, cv2.NORM_MINMAX)
        _, mask = cv2.threshold(noise, 25, 255, cv2.THRESH_BINARY)
        return mask.astype(bool)

    def adaptive_canny_edge(self, image_np):
        """自适应Canny边缘检测"""
        gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        otsu_val, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        low_threshold = int(otsu_val * 0.5)
        high_threshold = int(otsu_val * 1.0)
        edges = cv2.Canny(blurred, low_threshold, high_threshold)
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)
        return edges.astype(bool)

    def multi_scale_pipeline(self, image):
        w, h = image.width, image.height
        final_mask = np.zeros((h, w), dtype=np.uint8)
        final_score_map = np.zeros((h, w), dtype=np.float32)

        transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        scales = [1.0, 0.75]
        for s in scales:
            new_w, new_h = int(w * s), int(h * s)
            resized = image.resize((new_w, new_h))
            img_tensor = transform(resized).unsqueeze(0).to(self.device)

            with torch.no_grad():
                pred = self.model(img_tensor)[0]

            masks = pred['masks'].cpu().numpy()
            scores = pred['scores'].cpu().numpy()

            for m, score in zip(masks, scores):
                # 进一步提高基础置信度门槛，低于 0.85 的检测框直接丢弃（针对训练不足的模型极易产生幻觉）
                if score < 0.85:
                    continue
                if score > 0.9:
                    binary = (m[0] > 0.5).astype(np.uint8)
                else:
                    binary = (m[0] > 0.65).astype(np.uint8)

                if s != 1.0:
                    binary = cv2.resize(binary, (w, h), interpolation=cv2.INTER_NEAREST)

                final_mask = cv2.bitwise_or(final_mask, binary)
                score_float = float(score)
                final_score_map = np.maximum(final_score_map, binary * score_float)

        return final_mask.astype(bool), final_score_map

    def confidence_filter(self, mask, score_map):
        # 提高最终像素的置信度要求（原为 0.45，现改为 0.65）
        filtered = (score_map > 0.65)
        return mask & filtered

    def ensemble_masks(self, dl_mask, freq_mask, noise_mask, canny_mask=None):
        dl = dl_mask.astype(np.uint8)
        # 取频域异常、噪声异常和边缘检测的并集
        if canny_mask is not None:
            physical_traces = (freq_mask | noise_mask | canny_mask).astype(np.uint8)
        else:
            physical_traces = (freq_mask | noise_mask).astype(np.uint8)

        # 连通域分析：对深度学习找出的每一块可疑区域单独验证
        num_labels, labels = cv2.connectedComponents(dl)
        final_mask = np.zeros_like(dl)
        
        for i in range(1, num_labels):
            comp = (labels == i).astype(np.uint8)
            overlap = cv2.bitwise_and(comp, physical_traces)
            
            area = np.sum(comp)
            overlap_area = np.sum(overlap)
            
            # 极其严格的判定：如果 DL 模型预测了一大块区域（比如西装），
            # 但这块区域内部和边缘几乎没有传统 CV 抓到的高频/噪声突变，则认定为 DL 幻觉（False Positive）并抹除。
            # 要求：物理异常面积占比大于 10%，或绝对物理异常像素 > 150
            if overlap_area > 150 or (overlap_area / area) > 0.1:
                final_mask = cv2.bitwise_or(final_mask, comp)
                
        return final_mask.astype(bool)

    def shape_filter(self, mask):
        if not mask.any():
            return mask
        mask_uint8 = mask.astype(np.uint8)
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        final = np.zeros_like(mask_uint8)
        for c in contours:
            area = cv2.contourArea(c)
            # 提高最小面积限制，过滤掉微小的噪点误判（原为 80，现改为 300）
            if area < 300:
                continue
            x, y, w, h = cv2.boundingRect(c)
            ratio = w / (h + 1e-6)
            if ratio > 8 or ratio < 0.1:
                continue
            cv2.drawContours(final, [c], -1, 255, -1)
        return final.astype(bool)

    def industrial_detect(self, image):
        if not self.is_loaded:
            return {'success': False, 'error': 'Model not loaded'}

        img_np = np.array(image)
        dl_mask, score_map = self.multi_scale_pipeline(image)
        dl_mask = self.confidence_filter(dl_mask, score_map)
        freq_mask = self.frequency_anomaly(img_np)
        noise_mask = self.noise_inconsistency(img_np)
        canny_mask = self.adaptive_canny_edge(img_np)
        fused_mask = self.ensemble_masks(dl_mask, freq_mask, noise_mask, canny_mask)
        final_mask = self.shape_filter(fused_mask)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
        final_mask = cv2.morphologyEx(final_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        final_mask = final_mask.astype(bool)

        prob = float(score_map.max()) if score_map.any() else 0.0

        return {
            'success': True,
            'mask': final_mask,
            'is_forged': bool(np.any(final_mask)),
            'forgery_probability': prob
        }

    def detect(self, image, threshold=0.35, refine_edge=True):
        return self.industrial_detect(image)

    def get_overlay_image(self, image, mask):
        overlay = np.array(image).copy()
        if mask.any():
            overlay[mask] = (overlay[mask] * 0.6 + np.array([255, 0, 0]) * 0.4).astype(np.uint8)
        return overlay

# ---------- 初始化局部篡改模型 ----------
detector = ForgeryDetector()
checkpoint_path = get_model_path()
if os.path.exists(checkpoint_path):
    detector.load_model(checkpoint_path)
else:
    print("=" * 60)
    print("[ERROR] 模型文件未找到！")
    print(f"  期望路径: {os.path.abspath(checkpoint_path)}")
    print("=" * 60)
    detector.is_loaded = False

# ---------- HTML 模板 ----------
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>基于深度学习的图像篡改检测系统</title>
    <style>
        * { margin:0; padding:0; box-sizing:border-box; }
        body { font-family: 'Inter', sans-serif; background: #f4f7fc; color: #1a2c3e; line-height: 1.5; padding: 2rem 1rem; }
        .container { max-width: 1200px; margin: 0 auto; }
        .card { background: white; border-radius: 24px; box-shadow: 0 4px 20px rgba(0,0,0,0.02); border: 1px solid #e2edf2; transition: 0.2s; padding: 1.5rem; }
        .hero { text-align: center; padding: 1.5rem 1rem 1rem; }
        .hero h1 { font-size: 2.2rem; color: #0b3b5f; }
        .upload-area { border: 2px dashed #bdd4e7; text-align: center; cursor: pointer; margin-bottom: 1.5rem; padding: 3rem; }
        .upload-icon { font-size: 3rem; color: #2c7da0; margin-bottom: 1rem; }
        button { background: #2c7da0; border: none; padding: 0.6rem 1.5rem; border-radius: 40px; color: white; cursor: pointer; }
        .loading { display: none; text-align: center; padding: 2rem; }
        .spinner { width: 40px; height: 40px; border: 4px solid #d0e2f0; border-top-color: #2c7da0; border-radius: 50%; animation: spin 0.8s linear infinite; margin: 0 auto 1rem; }
        @keyframes spin { to { transform: rotate(360deg); } }
        
        .dashboard { display: flex; flex-direction: column; align-items: center; justify-content: center; margin-top: 1.5rem; }
        .verdict-card { text-align: center; padding: 2.5rem; border-radius: 16px; background: #fafdff; border: 1px solid #eef2f8; width: 100%; max-width: 600px; box-shadow: 0 4px 15px rgba(0,0,0,0.03); }
        .verdict-status { font-size: 2rem; font-weight: bold; margin-bottom: 1.5rem; }
        .prob-details { display: flex; justify-content: space-around; font-size: 1.1rem; color: #5c7a8f; margin-top: 1rem; }
        .prob-item { display: flex; flex-direction: column; align-items: center; }
        .prob-value { font-size: 1.8rem; font-weight: 800; color: #2c7da0; margin-top: 0.3rem; }
        
        .forged { color: #d9534f; }
        .authentic { color: #5cb85c; }
        
        .result-grid { display: flex; flex-wrap: wrap; justify-content: center; gap: 1.5rem; margin-top: 1.5rem; }
        .result-grid .result-image-card { flex: 0 1 360px; }
        .result-image-card { border-radius: 12px; overflow: hidden; border: 1px solid #e2edf2; }
        .result-image-card h4 { text-align: center; padding: 0.8rem; background: #fafdff; border-bottom: 1px solid #e2edf2; }
        .result-image-card img { width: 100%; display: block; }
    </style>
</head>
<body>
<div class="container">
    <div class="hero"><h1>基于深度学习的图像篡改检测系统</h1></div>
    <div class="card upload-area" id="uploadArea">
        <div class="upload-icon">📂</div>
        <h3>点击或拖拽上传图片进行全方位检测</h3>
        <input type="file" id="fileInput" accept="image/*" style="display: none;">
        <button id="selectBtn" style="margin-top: 1.5rem;">选择文件</button>
    </div>
    
    <div class="loading" id="loading">
        <div class="spinner"></div>
        <p>多特征篡改融合推理中，请稍候...</p>
    </div>

    <div id="resultArea" style="display: none;">
        <div class="dashboard">
            <div class="verdict-card">
                <div id="mainVerdict" class="verdict-status"></div>
                <div class="prob-details">
                    <div class="prob-item">
                        <span>篡改置信度</span>
                        <span id="tamperProb" class="prob-value"></span>
                    </div>
                </div>
            </div>
        </div>

        <div class="result-grid" id="imageGrid"></div>
    </div>
</div>

<script>
    const fileInput = document.getElementById('fileInput');
    const uploadArea = document.getElementById('uploadArea');
    const selectBtn = document.getElementById('selectBtn');
    
    selectBtn.addEventListener('click', () => fileInput.click());
    uploadArea.addEventListener('click', (e) => { if(e.target !== selectBtn) fileInput.click(); });
    fileInput.addEventListener('change', (e) => { if(e.target.files.length) uploadFile(e.target.files[0]); });
    
    uploadArea.addEventListener('dragover', (e) => { e.preventDefault(); uploadArea.style.borderColor = '#2c7da0'; });
    uploadArea.addEventListener('dragleave', () => { uploadArea.style.borderColor = '#bdd4e7'; });
    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.style.borderColor = '#bdd4e7';
        if (e.dataTransfer.files.length) uploadFile(e.dataTransfer.files[0]);
    });
    
    async function uploadFile(file) {
        document.getElementById('loading').style.display = 'block';
        document.getElementById('resultArea').style.display = 'none';
        
        const formData = new FormData();
        formData.append('image', file);
        
        try {
            const res = await fetch('/detect', { method: 'POST', body: formData });
            const data = await res.json();
            
            if(data.success) {
                const mainVerdict = document.getElementById('mainVerdict');
                let verdictText = '';
                let statusClass = '';

                // 判定逻辑
                if (data.is_forged) {
                    verdictText = '警告：检测到局部人为篡改';
                    statusClass = 'forged';
                } else {
                    verdictText = '正常自然图像';
                    statusClass = 'authentic';
                }

                mainVerdict.innerHTML = `<span class="${statusClass}">${verdictText}</span>`;

                document.getElementById('tamperProb').innerText = (data.forgery_probability * 100).toFixed(1) + '%';

                // 图像
                let html = '';
                if(data.original_image) html += `<div class="result-image-card"><h4>原始图像</h4><img src="${data.original_image}"></div>`;
                if(data.is_forged && data.overlay_image) html += `<div class="result-image-card"><h4>篡改区域标注</h4><img src="${data.overlay_image}"></div>`;
                document.getElementById('imageGrid').innerHTML = html;
                
                document.getElementById('resultArea').style.display = 'block';
            } else {
                alert('检测失败: ' + data.error);
            }
        } catch(err) {
            alert('网络错误: ' + err);
        } finally {
            document.getElementById('loading').style.display = 'none';
        }
    }
</script>
</body>
</html>
'''

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/detect', methods=['POST'])
def detect():
    try:
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No image uploaded'})
        file = request.files['image']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'Empty filename'})
        
        image = Image.open(file.stream).convert('RGB')

        # 局部篡改检测
        result = detector.detect(image, threshold=0.35, refine_edge=False)
        if not result.get('success'):
            return jsonify({'success': False, 'error': result.get('error', 'Detection failed')})

        # 图片转 Base64
        original_buffer = io.BytesIO()
        image.save(original_buffer, format='PNG')
        original_base64 = base64.b64encode(original_buffer.getvalue()).decode()

        overlay = detector.get_overlay_image(image, result['mask'])
        overlay_img = Image.fromarray(overlay)
        overlay_buffer = io.BytesIO()
        overlay_img.save(overlay_buffer, format='PNG')
        overlay_base64 = base64.b64encode(overlay_buffer.getvalue()).decode()

        return jsonify({
            'success': True,
            'is_forged': result['is_forged'],
            'forgery_probability': result['forgery_probability'],
            'original_image': f'data:image/png;base64,{original_base64}',
            'overlay_image': f'data:image/png;base64,{overlay_base64}',
        })
    except Exception as e:
        print(e)
        return jsonify({'success': False, 'error': str(e)})

def run_flask():
    app.run(host='127.0.0.1', port=5000, debug=False, threaded=True)

if __name__ == '__main__':
    flask_thread = threading.Thread(target=run_flask, daemon=True)
    flask_thread.start()
    time.sleep(2)
    webview.create_window('基于深度学习的图像篡改检测系统', 'http://127.0.0.1:5000', width=1200, height=800, resizable=True)
    webview.start()