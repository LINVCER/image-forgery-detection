#!/usr/bin/env python3
"""
模型下载脚本
从 Hugging Face Hub 下载预训练的 Mask R-CNN 模型文件
"""

import os
import sys

# 配置
MODEL_DIR = "checkpoints_maskrcnn"
MODEL_FILE = "best_model.pth"
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_FILE)

# Hugging Face 仓库信息（上传模型后更新）
HF_REPO = "LINVCER/image-forgery-detection"
HF_FILENAME = "best_model.pth"


def download_from_huggingface():
    """从 Hugging Face Hub 下载模型"""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("缺少 huggingface_hub 库，正在安装...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "huggingface_hub"])
        from huggingface_hub import hf_hub_download

    print(f"正在从 Hugging Face 下载模型...")
    print(f"  仓库: {HF_REPO}")
    print(f"  文件: {HF_FILENAME}")
    print()

    try:
        # 下载文件
        downloaded_path = hf_hub_download(
            repo_id=HF_REPO,
            filename=HF_FILENAME,
            local_dir=MODEL_DIR,
            local_dir_use_symlinks=False
        )

        # 如果下载到子目录，移动到正确位置
        if downloaded_path != MODEL_PATH and os.path.exists(downloaded_path):
            import shutil
            os.makedirs(MODEL_DIR, exist_ok=True)
            shutil.move(downloaded_path, MODEL_PATH)
            # 清理空目录
            parent = os.path.dirname(downloaded_path)
            if parent != MODEL_DIR and os.path.exists(parent):
                try:
                    os.rmdir(parent)
                except OSError:
                    pass

        print("✓ 模型下载完成！")
        return True

    except Exception as e:
        print(f"下载失败: {e}")
        return False


def download_with_urllib(url, dest_path):
    """使用 urllib 下载（备用方案）"""
    import urllib.request

    try:
        response = urllib.request.urlopen(url)
        total_size = int(response.headers.get('Content-Length', 0))
        downloaded = 0
        block_size = 8192

        os.makedirs(os.path.dirname(dest_path), exist_ok=True)

        print(f"正在下载模型文件...")
        print(f"  目标: {dest_path}")
        if total_size > 0:
            print(f"  大小: {total_size / (1024*1024):.1f} MB")
        print()

        with open(dest_path, 'wb') as f:
            while True:
                block = response.read(block_size)
                if not block:
                    break
                downloaded += len(block)
                f.write(block)

                # 显示进度
                if total_size > 0:
                    percent = downloaded / total_size * 100
                    bar_len = 40
                    filled = int(bar_len * downloaded / total_size)
                    bar = '█' * filled + '░' * (bar_len - filled)
                    print(f'\r  [{bar}] {percent:.1f}% ({downloaded/(1024*1024):.1f}/{total_size/(1024*1024):.1f} MB)', end='', flush=True)

        print()
        print()
        print("✓ 模型下载完成！")
        return True

    except Exception as e:
        print(f"\n下载失败: {e}")
        return False


def main():
    print("=" * 60)
    print("  图形篡改检测系统 - 模型下载工具")
    print("=" * 60)
    print()

    # 检查是否已存在
    if os.path.exists(MODEL_PATH):
        size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
        print(f"模型文件已存在: {MODEL_PATH}")
        print(f"  文件大小: {size_mb:.1f} MB")
        print()
        choice = input("是否重新下载？(y/N): ").strip().lower()
        if choice != 'y':
            print("跳过下载。")
            return True

    # 尝试从 Hugging Face 下载
    print("下载方式: Hugging Face Hub")
    print()
    success = download_from_huggingface()

    if success and os.path.exists(MODEL_PATH):
        size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
        print()
        print(f"模型已保存到: {os.path.abspath(MODEL_PATH)}")
        print(f"文件大小: {size_mb:.1f} MB")
        print()
        print("现在可以运行 python app.py 启动应用了！")
        return True
    else:
        print()
        print("下载失败，请尝试以下方法：")
        print("  1. 检查网络连接")
        print("  2. 手动下载模型文件:")
        print(f"     https://huggingface.co/{HF_REPO}")
        print(f"     保存到: {os.path.abspath(MODEL_PATH)}")
        print()
        print("  或安装 huggingface_hub 后重试:")
        print("     pip install huggingface_hub")
        return False


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
