#!/usr/bin/env python3
"""
Quick start script for AI Fire Detection System v2
Usage: python scripts/run.py [--train] [--port 8000]
"""
import os
import sys
import subprocess
import argparse
from pathlib import Path

def check_model():
    model_path = Path("models/fire_resnet18_best.pth")
    if not model_path.exists():
        print("⚠️  模型文件不存在: models/fire_resnet18_best.pth")
        print("   请先准备数据并运行训练:")
        print("   python scripts/prepare_firenet.py --zip FireNET-master.zip")
        print("   python scripts/train.py --data-dir data")
        return False
    return True

def train_model():
    print("🚀 开始训练模型...")
    result = subprocess.run([sys.executable, "scripts/train.py", "--data-dir", "data", "--epochs", "30"])
    return result.returncode == 0

def start_server(port=8000):
    print(f"🌐 启动服务: http://localhost:{port}")
    os.environ["API_PORT"] = str(port)
    os.chdir("backend")
    result = subprocess.run([sys.executable, "-m", "app.main"])
    return result.returncode

def main():
    parser = argparse.ArgumentParser(description="AI Fire Detection System v2")
    parser.add_argument("--train", action="store_true", help="训练模式")
    parser.add_argument("--port", type=int, default=8000, help="服务端口")
    parser.add_argument("--prepare-data", action="store_true", help="准备数据集")
    args = parser.parse_args()

    # Check dependencies
    try:
        import torch, cv2, fastapi
    except ImportError as e:
        print(f"❌ 缺少依赖: {e}")
        print("请先安装依赖: pip install -r requirements.txt")
        sys.exit(1)

    if args.prepare_data:
        if Path("FireNET-master.zip").exists():
            print("📦 准备数据集...")
            subprocess.run([sys.executable, "scripts/prepare_firenet.py", "--zip", "FireNET-master.zip"])
        else:
            print("❌ 未找到 FireNET-master.zip")
            print("请从 https://github.com/OlafenwaMoses/FireNET 下载")
        return

    if args.train:
        if train_model():
            print("✅ 训练完成")
        else:
            print("❌ 训练失败")
        return

    if not check_model():
        print("\n是否继续启动? (将使用传统CV检测) [y/N]", end=" ")
        if input().lower() != 'y':
            print("取消启动")
            return

    start_server(args.port)

if __name__ == "__main__":
    main()
