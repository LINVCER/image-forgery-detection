#!/usr/bin/env python3
"""
图形篡改检测系统 - 一键启动脚本
检查环境、依赖和模型文件后启动应用
"""

import os
import sys
import subprocess


def check_python_version():
    """检查 Python 版本"""
    if sys.version_info < (3, 8):
        print("✗ Python 版本过低，需要 Python 3.8+")
        print(f"  当前版本: {sys.version}")
        return False
    print(f"✓ Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
    return True


def check_dependencies():
    """检查依赖是否安装"""
    required = ['flask', 'torch', 'torchvision', 'cv2', 'PIL', 'webview']
    missing = []

    for pkg in required:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)

    if missing:
        print(f"✗ 缺少依赖: {', '.join(missing)}")
        print("  请运行: pip install -r requirements.txt")
        return False

    print("✓ 依赖检查通过")
    return True


def check_model():
    """检查模型文件是否存在"""
    model_path = os.path.join("checkpoints_maskrcnn", "best_model.pth")
    if os.path.exists(model_path):
        size_mb = os.path.getsize(model_path) / (1024 * 1024)
        print(f"✓ 模型文件已存在 ({size_mb:.1f} MB)")
        return True

    print("✗ 模型文件未找到")
    print(f"  期望路径: {os.path.abspath(model_path)}")
    print()
    choice = input("是否现在下载模型？(Y/n): ").strip().lower()
    if choice in ('', 'y', 'yes'):
        print()
        result = subprocess.run([sys.executable, "download_model.py"])
        return result.returncode == 0
    else:
        print("  请手动下载模型或运行: python download_model.py")
        return False


def check_gpu():
    """检查 GPU 可用性"""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            print(f"✓ GPU 可用: {gpu_name}")
        else:
            print("⚠ GPU 不可用，将使用 CPU（推理速度较慢）")
    except Exception:
        pass
    return True


def main():
    print("=" * 60)
    print("  智验真假 - 图形篡改检测系统")
    print("=" * 60)
    print()
    print("正在检查运行环境...")
    print()

    # 环境检查
    checks = [
        check_python_version,
        check_dependencies,
        check_model,
        check_gpu,
    ]

    for check in checks:
        if not check():
            print()
            print("环境检查未通过，请解决上述问题后重试。")
            input("按 Enter 键退出...")
            sys.exit(1)
        print()

    # 启动应用
    print("=" * 60)
    print("  环境检查通过，正在启动应用...")
    print("=" * 60)
    print()

    # 导入并启动 app
    try:
        import app
        # app.py 的 if __name__ == '__main__' 块会处理启动
    except KeyboardInterrupt:
        print("\n应用已停止。")
    except Exception as e:
        print(f"\n启动失败: {e}")
        input("按 Enter 键退出...")
        sys.exit(1)


if __name__ == '__main__':
    # 切换到脚本所在目录
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
