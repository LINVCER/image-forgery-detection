import os
import sys
import io
import base64
import threading
import time
import cv2
import numpy as np
import torch
from PIL import Image
from flask import Flask, request, jsonify, render_template_string
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision import transforms as T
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
    return 'checkpoints_maskrcnn/best_model.pth'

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
            num_classes = 2
            in_features = model.roi_heads.box_predictor.cls_score.in_features
            model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
            in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
            model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)

            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            model.to(self.device)
            model.eval()

            self.model = model
            self.is_loaded = True
            print("[OK] Model loaded")
            return True
        except Exception as e:
            print(f"[ERROR] {e}")
            return False

    # ---------- 1. 频域异常检测 ----------
    def frequency_anomaly(self, image_np):
        gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude = np.log(np.abs(fshift) + 1)
        norm = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, mask = cv2.threshold(norm, 180, 255, cv2.THRESH_BINARY)
        return mask.astype(bool)

    # ---------- 2. 噪声不一致检测 ----------
    def noise_inconsistency(self, image_np):
        gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (5,5), 0)
        noise = cv2.absdiff(gray, blur)
        noise = cv2.normalize(noise, None, 0, 255, cv2.NORM_MINMAX)
        _, mask = cv2.threshold(noise, 25, 255, cv2.THRESH_BINARY)
        return mask.astype(bool)

    # ---------- 3. 多尺度推理（返回掩码 + 置信度映射） ----------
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
                if score < 0.3:
                    continue
                # 双阈值策略
                if score > 0.6:
                    binary = (m[0] > 0.6).astype(np.uint8)
                else:
                    binary = (m[0] > 0.4).astype(np.uint8)

                if s != 1.0:
                    binary = cv2.resize(binary, (w, h), interpolation=cv2.INTER_NEAREST)

                final_mask = cv2.bitwise_or(final_mask, binary)
                # 保留每个位置的最大置信度
                score_float = float(score)
                final_score_map = np.maximum(final_score_map, binary * score_float)

        return final_mask.astype(bool), final_score_map

    # ---------- 4. 置信度过滤 ----------
    def confidence_filter(self, mask, score_map):
        # 低置信度区域直接移除
        filtered = (score_map > 0.45)
        return mask & filtered

    # ---------- 5. 核心-边缘分离融合（抗误检） ----------
    def ensemble_masks(self, dl_mask, freq_mask, noise_mask):
        dl = dl_mask.astype(np.uint8)

        # 核心区域（更可靠）
        kernel_core = np.ones((3,3), np.uint8)
        core = cv2.erode(dl, kernel_core)

        # 边缘区域（允许辅助特征补充）
        kernel_edge = np.ones((5,5), np.uint8)
        dilated = cv2.dilate(dl, kernel_edge)
        edge = dilated - core

        # 辅助特征必须同时出现在频域和噪声中（提高置信度）
        aux = (freq_mask & noise_mask).astype(np.uint8)

        # 最终：核心 + 边缘内同时有辅助特征的区域
        final = core | (edge & aux)
        return final.astype(bool)

    # ---------- 6. 形状过滤 ----------
    def shape_filter(self, mask):
        if not mask.any():
            return mask
        # 确保输入为 uint8 类型
        mask_uint8 = mask.astype(np.uint8)
        contours, _ = cv2.findContours(mask_uint8,
                                       cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        final = np.zeros_like(mask_uint8)  # 此时 final 为 uint8
        for c in contours:
            area = cv2.contourArea(c)
            if area < 80:
                continue
            x, y, w, h = cv2.boundingRect(c)
            ratio = w / (h + 1e-6)
            if ratio > 8 or ratio < 0.1:
                continue
            cv2.drawContours(final, [c], -1, 255, -1)
        return final.astype(bool)

    # ---------- 7. 工业级检测主流程 ----------
    def industrial_detect(self, image):
        if not self.is_loaded:
            return {'success': False, 'error': 'Model not loaded'}

        img_np = np.array(image)

        # 1. 深度学习多尺度检测 + 置信度映射
        dl_mask, score_map = self.multi_scale_pipeline(image)

        # 2. 置信度过滤
        dl_mask = self.confidence_filter(dl_mask, score_map)

        # 3. 辅助特征
        freq_mask = self.frequency_anomaly(img_np)
        noise_mask = self.noise_inconsistency(img_np)

        # 4. 融合（核心-边缘分离）
        fused_mask = self.ensemble_masks(dl_mask, freq_mask, noise_mask)

        # 5. 形状过滤
        final_mask = self.shape_filter(fused_mask)

        # 6. 小核闭运算填补内部小孔
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
        final_mask = cv2.morphologyEx(final_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        final_mask = final_mask.astype(bool)

        # 获取全局最高置信度（用于显示）
        prob = float(score_map.max()) if score_map.any() else 0.0

        return {
            'success': True,
            'mask': final_mask,
            'is_forged': bool(np.any(final_mask)),
            'forgery_probability': prob
        }

    # 兼容旧接口
    def detect(self, image, threshold=0.35, refine_edge=True):
        # 参数保留，但工业流程内部使用固定阈值策略
        return self.industrial_detect(image)

    def get_overlay_image(self, image, mask):
        overlay = np.array(image).copy()
        if mask.any():
            overlay[mask] = (overlay[mask] * 0.6 + np.array([255, 0, 0]) * 0.4).astype(np.uint8)
        return overlay

# ---------- 初始化模型 ----------
detector = ForgeryDetector()
checkpoint_path = get_model_path()
if os.path.exists(checkpoint_path):
    detector.load_model(checkpoint_path)
else:
    print("=" * 60)
    print("[ERROR] 模型文件未找到！")
    print(f"  期望路径: {os.path.abspath(checkpoint_path)}")
    print()
    print("  请先下载模型文件：")
    print("  方法1: 运行 python download_model.py")
    print("  方法2: 手动下载并放置到 checkpoints_maskrcnn/best_model.pth")
    print("=" * 60)
    detector.is_loaded = False

# ---------- HTML 模板（阈值滑块保留，默认 0.35） ----------
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>智验真假-篡改检测 </title>
    <style>
        * { margin:0; padding:0; box-sizing:border-box; }
        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #f4f7fc;
            color: #1a2c3e;
            line-height: 1.5;
            padding: 2rem 1rem;
        }
        .container { max-width: 1200px; margin: 0 auto; }
        .card {
            background: white;
            border-radius: 24px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.02), 0 1px 2px rgba(0,0,0,0.05);
            border: 1px solid #e2edf2;
            transition: 0.2s;
        }
        .hero { text-align: center; padding: 1.5rem 1rem 1rem; }
        .hero h1 { font-size: 2rem; font-weight: 600; color: #0b3b5f; letter-spacing: -0.01em; }
        .hero p { color: #5c7a8f; font-size: 0.95rem; margin-top: 0.25rem; }
        .upload-area {
            background: #ffffff;
            border: 2px dashed #bdd4e7;
            border-radius: 24px;
            padding: 2rem;
            text-align: center;
            cursor: pointer;
            transition: all 0.2s;
            margin-bottom: 1.5rem;
        }
        .upload-area:hover { border-color: #2c7da0; background: #f9fcff; }
        .upload-icon { font-size: 2.5rem; margin-bottom: 0.75rem; color: #2c7da0; }
        .upload-area h3 { font-size: 1.2rem; font-weight: 500; color: #1e4a6e; }
        .upload-area p { font-size: 0.8rem; color: #7a9cbb; }
        .control-bar {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            padding: 0.8rem 1.2rem;
            background: #ffffff;
            border-radius: 60px;
            margin-bottom: 1.5rem;
        }
        .slider-group { display: flex; align-items: center; gap: 0.8rem; }
        .slider-group label { font-size: 0.85rem; font-weight: 500; color: #2c5a7a; }
        input[type="range"] { width: 160px; accent-color: #2c7da0; }
        .badge {
            background: #eef3fa;
            border-radius: 40px;
            padding: 0.2rem 0.8rem;
            font-size: 0.75rem;
            font-weight: 500;
            color: #1e4a6e;
        }
        button {
            background: #2c7da0;
            border: none;
            padding: 0.4rem 1.2rem;
            border-radius: 40px;
            color: white;
            font-weight: 500;
            font-size: 0.85rem;
            cursor: pointer;
            transition: 0.2s;
        }
        button:hover { background: #1f5e7a; transform: translateY(-1px); }
        .loading { display: none; text-align: center; padding: 1.5rem; }
        .spinner {
            width: 32px;
            height: 32px;
            border: 3px solid #d0e2f0;
            border-top-color: #2c7da0;
            border-radius: 50%;
            animation: spin 0.6s linear infinite;
            margin: 0 auto 0.8rem;
        }
        @keyframes spin { to { transform: rotate(360deg); } }
        .result-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
            gap: 1.2rem;
            margin-top: 1.2rem;
        }
        .result-card {
            background: white;
            border-radius: 20px;
            overflow: hidden;
            border: 1px solid #e2edf2;
        }
        .result-card h4 {
            padding: 0.75rem;
            font-size: 0.85rem;
            text-align: center;
            background: #fafdff;
            border-bottom: 1px solid #eef2f8;
            color: #1e4a6e;
        }
        .result-card img { width: 100%; display: block; background: #f4f7fc; }
        .verdict { font-size: 1.4rem; font-weight: 600; margin: 0.8rem 0; }
        .forged { color: #d9534f; }
        .authentic { color: #5cb85c; }
        .prob-value { font-size: 1.6rem; font-weight: 700; color: #2c7da0; }
        .error {
            display: none;
            background: #fdeded;
            border-left: 4px solid #d9534f;
            padding: 0.8rem;
            border-radius: 16px;
            margin-top: 1rem;
            color: #a94442;
        }
        footer { text-align: center; margin-top: 2rem; font-size: 0.7rem; color: #8aaec0; }
        @media (max-width: 700px) {
            .control-bar { flex-direction: column; align-items: stretch; border-radius: 24px; }
            .slider-group { justify-content: space-between; }
        }
    </style>
</head>
<body>
<div class="container">
    <div class="hero">
        <h1>智验真假-篡改检测 </h1>
    </div>
    <div class="card upload-area" id="uploadArea">
        <div class="upload-icon">📂</div>
        <h3>点击或拖拽上传图片</h3>
        <p>支持 JPG, PNG, TIFF (≤20MB)</p>
        <input type="file" id="fileInput" accept="image/*" style="display: none;">
        <button id="selectBtn" style="margin-top: 0.8rem;">选择文件</button>
    </div>
    <div class="card control-bar">
        <div class="slider-group">
            <label>🎚️ 阈值参考</label>
            <input type="range" id="thresholdSlider" min="0.2" max="0.8" step="0.01" value="0.35">
            <span id="threshValue" class="badge">0.35</span>
        </div>
        <div><span class="badge">⏱️ <span id="inferenceTime">—</span> ms</span></div>
    </div>
    <div class="loading" id="loading">
        <div class="spinner"></div>
        <p>多特征融合推理中，请稍候...</p>
    </div>
    <div id="resultArea" style="display: none;">
        <div class="card" style="padding: 1.2rem;">
            <div class="verdict" id="verdict"></div>
            <div class="prob-value" id="probDisplay"></div>
            <div class="result-grid" id="imageGrid"></div>
        </div>
    </div>
    <div class="error" id="errorMsg"></div>
    <footer>© 2026 · 智验真假</footer>
</div>
<script>
    (function() {
        const fileInput = document.getElementById('fileInput');
        const uploadArea = document.getElementById('uploadArea');
        const selectBtn = document.getElementById('selectBtn');
        const loadingDiv = document.getElementById('loading');
        const resultArea = document.getElementById('resultArea');
        const errorDiv = document.getElementById('errorMsg');
        const threshSlider = document.getElementById('thresholdSlider');
        const threshSpan = document.getElementById('threshValue');
        const inferenceSpan = document.getElementById('inferenceTime');
        let currentFile = null;

        if (threshSlider) {
            threshSlider.addEventListener('input', () => {
                threshSpan.innerText = parseFloat(threshSlider.value).toFixed(2);
                if (currentFile) detectImage(currentFile);
            });
        }
        if (selectBtn) selectBtn.addEventListener('click', () => fileInput.click());
        if (uploadArea) {
            uploadArea.addEventListener('click', (e) => { if (e.target !== selectBtn) fileInput.click(); });
            uploadArea.addEventListener('dragover', (e) => { e.preventDefault(); uploadArea.style.borderColor = '#2c7da0'; });
            uploadArea.addEventListener('dragleave', () => { uploadArea.style.borderColor = '#bdd4e7'; });
            uploadArea.addEventListener('drop', (e) => {
                e.preventDefault();
                uploadArea.style.borderColor = '#bdd4e7';
                const files = e.dataTransfer.files;
                if (files.length) handleFile(files[0]);
            });
        }
        if (fileInput) fileInput.addEventListener('change', (e) => { if (e.target.files.length) handleFile(e.target.files[0]); });

        function handleFile(file) {
            currentFile = file;
            const reader = new FileReader();
            reader.onload = () => detectImage(file);
            reader.readAsDataURL(file);
        }

        async function detectImage(file) {
            loadingDiv.style.display = 'block';
            resultArea.style.display = 'none';
            errorDiv.style.display = 'none';
            const formData = new FormData();
            formData.append('image', file);
            if (threshSlider) formData.append('threshold', parseFloat(threshSlider.value));
            const start = performance.now();
            try {
                const res = await fetch('/detect', { method: 'POST', body: formData });
                const data = await res.json();
                const elapsed = (performance.now() - start).toFixed(0);
                if (inferenceSpan) inferenceSpan.innerText = elapsed;
                if (data.success) showResult(data);
                else showError(data.error || '检测失败');
            } catch (err) {
                showError('网络错误: ' + err.message);
            } finally {
                loadingDiv.style.display = 'none';
            }
        }

        function showResult(data) {
            resultArea.style.display = 'block';
            const verdictDiv = document.getElementById('verdict');
            const probDiv = document.getElementById('probDisplay');
            const gridDiv = document.getElementById('imageGrid');
            if (verdictDiv) {
                verdictDiv.innerHTML = data.is_forged 
                    ? '<span class="forged">⚠️ 检测到篡改区域</span>' 
                    : '<span class="authentic">✅ 图像真实，未检测到篡改</span>';
            }
            if (probDiv) {
                probDiv.innerHTML = `篡改置信度 <span class="prob-value">${(data.forgery_probability * 100).toFixed(1)}%</span>`;
            }
            let html = '';
            if (data.original_image) html += `<div class="result-card"><h4>原始图像</h4><img src="${data.original_image}"></div>`;
            if (data.overlay_image) html += `<div class="result-card"><h4>篡改区域标注</h4><img src="${data.overlay_image}"></div>`;
            if (gridDiv) gridDiv.innerHTML = html;
        }

        function showError(msg) {
            errorDiv.style.display = 'block';
            errorDiv.innerHTML = `❌ ${msg}`;
        }
    })();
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
        threshold = float(request.form.get('threshold', 0.35))
        image = Image.open(file.stream).convert('RGB')
        original_buffer = io.BytesIO()
        image.save(original_buffer, format='PNG')
        original_base64 = base64.b64encode(original_buffer.getvalue()).decode()

        result = detector.detect(image, threshold=threshold, refine_edge=False)
        if not result.get('success'):
            return jsonify({'success': False, 'error': result.get('error', 'Detection failed')})

        mask = (result['mask'] * 255).astype('uint8')
        mask_img = Image.fromarray(mask)
        mask_buffer = io.BytesIO()
        mask_img.save(mask_buffer, format='PNG')
        mask_base64 = base64.b64encode(mask_buffer.getvalue()).decode()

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
            'mask_image': f'data:image/png;base64,{mask_base64}',
            'overlay_image': f'data:image/png;base64,{overlay_base64}'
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
    webview.create_window('智验真假', 'http://127.0.0.1:5002', width=1200, height=800, resizable=True)
    webview.start()