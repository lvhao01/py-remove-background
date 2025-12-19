#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
下载 RMBG-1.4 模型到本地
"""

import os
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download


def download_model(model_dir=None):
    """
    下载RMBG-1.4模型到本地
    
    Args:
        model_dir: 模型保存目录，如果为None则使用默认路径
    """
    if model_dir is None:
        script_dir = Path(__file__).parent.absolute()
        model_dir = script_dir / "models" / "briaai" / "RMBG-1.4"
    else:
        model_dir = Path(model_dir)
    
    model_dir.mkdir(parents=True, exist_ok=True)
    
    repo_id = "briaai/RMBG-1.4"
    
    print(f"正在从 Hugging Face 下载模型: {repo_id}")
    print(f"保存位置: {model_dir}")
    print("-" * 50)
    
    try:
        # 方法1: 尝试直接下载model.onnx文件
        try:
            print("尝试下载 model.onnx 文件...")
            model_path = hf_hub_download(
                repo_id=repo_id,
                filename="model.onnx",
                local_dir=str(model_dir),
                local_dir_use_symlinks=False
            )
            print(f"✓ 模型下载成功: {model_path}")
            return model_path
        except Exception as e:
            print(f"直接下载失败: {e}")
            print("尝试下载整个仓库...")
        
        # 方法2: 下载整个仓库快照
        print("正在下载整个模型仓库...")
        snapshot_path = snapshot_download(
            repo_id=repo_id,
            local_dir=str(model_dir),
            local_dir_use_symlinks=False
        )
        print(f"✓ 模型下载成功: {snapshot_path}")
        
        # 查找model.onnx文件
        model_file = model_dir / "model.onnx"
        if not model_file.exists():
            # 尝试在不同位置查找
            for root, dirs, files in os.walk(model_dir):
                for file in files:
                    if file == "model.onnx":
                        model_file = Path(root) / file
                        break
                if model_file.exists():
                    break
        
        if model_file.exists():
            print(f"✓ 找到模型文件: {model_file}")
            return str(model_file)
        else:
            print("⚠ 警告: 未找到 model.onnx 文件")
            print("模型文件可能位于:", model_dir)
            return str(model_dir)
        
    except Exception as e:
        print(f"✗ 下载失败: {e}")
        print("\n提示:")
        print("1. 检查网络连接")
        print("2. 确保已安装 huggingface_hub: pip install huggingface_hub")
        print("3. 可能需要登录 Hugging Face: huggingface-cli login")
        raise


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="下载 RMBG-1.4 模型到本地"
    )
    
    parser.add_argument(
        '--model-dir',
        help='模型保存目录（默认: ./models/briaai/RMBG-1.4）'
    )
    
    args = parser.parse_args()
    
    try:
        download_model(args.model_dir)
        print("\n✓ 模型下载完成！")
        print("\n现在可以使用以下命令处理图片:")
        print("  python remove_bg.py input.jpg output.png")
    except Exception as e:
        print(f"\n✗ 错误: {e}")
        import sys
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

