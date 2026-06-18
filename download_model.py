#!/usr/bin/env python3
"""
模型下载脚本
从 GitHub Releases 下载预训练的 Mask R-CNN 模型文件
"""

import os
import sys
import urllib.request
import hashlib

# 配置
MODEL_DIR = "checkpoints_maskrcnn"
MODEL_FILE = "best_model.pth"
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_FILE)

# GitHub Releases 下载地址（请在上传模型后更新此链接）
DOWNLOAD_URL = "https://github.com/LINVCER/image-forgery-detection/releases/download/v1.0/best_model.pth"

# 模型文件 MD5（可选，用于校验）
EXPECTED_MD5 = None  # 下载后可填入实际值


def download_with_progress(url, dest_path):
    """带进度条的下载函数"""
    try:
        response = urllib.request.urlopen(url)
        total_size = int(response.headers.get('Content-Length', 0))
        downloaded = 0
        block_size = 8192

        os.makedirs(os.path.dirname(dest_path), exist_ok=True)

        print(f"正在下载模型文件...")
        print(f"  目标: {dest_path}")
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

    except urllib.error.HTTPError as e:
        print(f"\n下载失败: HTTP Error {e.code}")
        print(f"  请检查下载链接是否有效: {url}")
        return False
    except Exception as e:
        print(f"\n下载失败: {e}")
        return False


def verify_md5(file_path, expected_md5):
    """校验 MD5"""
    if expected_md5 is None:
        return True
    print("正在校验文件...")
    md5 = hashlib.md5()
    with open(file_path, 'rb') as f:
        for block in iter(lambda: f.read(8192), b''):
            md5.update(block)
    actual = md5.hexdigest()
    if actual == expected_md5:
        print("✓ MD5 校验通过")
        return True
    else:
        print(f"✗ MD5 校验失败")
        print(f"  期望: {expected_md5}")
        print(f"  实际: {actual}")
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

    # 下载
    print(f"下载链接: {DOWNLOAD_URL}")
    print()

    success = download_with_progress(DOWNLOAD_URL, MODEL_PATH)

    if success:
        # 校验
        if EXPECTED_MD5:
            verify_md5(MODEL_PATH, EXPECTED_MD5)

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
        print(f"     {DOWNLOAD_URL}")
        print(f"     保存到: {os.path.abspath(MODEL_PATH)}")
        return False


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
