# 🔍 智验真假 - 图形篡改检测系统

基于 Mask R-CNN 深度学习模型的图像篡改检测系统，能够自动定位和标注图像中的伪造/篡改区域。

## ✨ 功能特点

- **多尺度检测**：使用 Mask R-CNN 在 1.0x 和 0.75x 两个尺度上进行推理
- **多特征融合**：结合深度学习、频域分析和噪声一致性检测
- **工业级后处理**：置信度过滤、核心-边缘融合、形状过滤、形态学闭运算
- **可视化界面**：基于 Flask + pywebview 的桌面应用，支持拖拽上传
- **实时反馈**：显示检测耗时、篡改置信度和标注结果

## 🚀 快速开始

### 环境要求

- Python 3.8+
- CUDA 11.8+（可选，GPU 加速）

### 安装步骤

**1. 克隆项目**

```bash
git clone https://github.com/LINVCER/image-forgery-detection.git
cd image-forgery-detection
```

**2. 安装依赖**

```bash
pip install -r requirements.txt
```

**3. 下载模型文件**

模型文件约 503MB，托管在 Hugging Face Hub：

```bash
python download_model.py
```

或手动下载：

- 下载链接：[Hugging Face - LINVCER/image-forgery-detection](https://huggingface.co/LINVCER/image-forgery-detection)
- 保存到：`checkpoints_maskrcnn/best_model.pth`

**4. 启动应用**

```bash
python app.py
```

或使用一键启动脚本（自动检查环境）：

```bash
python run.py
```

启动后会自动打开桌面窗口，显示检测界面。

## 📁 项目结构

```
image-forgery-detection/
├── app.py                  # 主应用（Flask + pywebview）
├── run.py                  # 一键启动脚本
├── download_model.py       # 模型下载脚本
├── requirements.txt        # Python 依赖
├── README.md               # 项目说明
├── .gitignore              # Git 忽略配置
│
├── checkpoints_maskrcnn/   # 模型文件目录（需下载）
│   └── best_model.pth      # Mask R-CNN 权重文件
│
├── dataset_coco.py         # COCO 数据集加载器
├── train_maskrcnn.py       # 模型训练脚本
├── prepare_coco.py         # LabelMe → COCO 格式转换
├── convert_new_data.py     # 数据格式转换工具
├── merge_all_annotations.py # 标注文件合并
├── resplit.py              # 数据集重划分
└── real_image_coco.py      # 真实图像标注生成
```

## 🔧 技术架构

### 检测流水线

```
输入图像
    │
    ├─→ Mask R-CNN 多尺度推理 (1.0x, 0.75x)
    │       │
    │       └─→ 置信度过滤 (>0.45)
    │
    ├─→ FFT 频域异常检测
    │
    ├─→ 高斯噪声不一致检测
    │
    └─→ 核心-边缘融合 + 形态学后处理
            │
            └─→ 输出：篡改区域掩码 + 置信度
```

### 技术栈

| 组件 | 技术 |
|------|------|
| 深度学习框架 | PyTorch + TorchVision |
| 检测模型 | Mask R-CNN (ResNet-50 + FPN) |
| Web 框架 | Flask |
| 桌面窗口 | pywebview |
| 图像处理 | OpenCV + NumPy |

## 📊 训练自己的模型

如果你想用自己的数据训练模型：

**1. 准备数据**

使用 LabelMe 标注篡改区域，然后转换为 COCO 格式：

```bash
python prepare_coco.py
```

**2. 开始训练**

```bash
python train_maskrcnn.py \
    --train_image_dir coco_dataset/train/images \
    --train_ann_file coco_dataset/train/annotations.json \
    --val_image_dir coco_dataset/val/images \
    --val_ann_file coco_dataset/val/annotations.json \
    --epochs 30 \
    --batch_size 2
```

训练完成后，模型会保存到 `checkpoints_maskrcnn/best_model.pth`。

## ❓ 常见问题

**Q: 启动时提示"模型文件未找到"怎么办？**

A: 运行 `python download_model.py` 下载模型文件。

**Q: GPU 不可用怎么办？**

A: 应用会自动使用 CPU 进行推理，只是速度较慢。如需 GPU 加速，请安装对应版本的 PyTorch：
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**Q: 检测结果不准确怎么办？**

A: 可以调整界面上的阈值滑块，或使用自己的数据重新训练模型。

## 📄 许可证

本项目仅供学习和研究使用。

## 🙏 致谢

- [PyTorch](https://pytorch.org/)
- [TorchVision](https://pytorch.org/vision/)
- [Flask](https://flask.palletsprojects.com/)
- [pywebview](https://pywebview.github.io/)
