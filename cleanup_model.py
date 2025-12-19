#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
清理模型文件，只保留必需的ONNX模型文件
可以删除PyTorch模型、示例文件、缓存等，节省约600MB空间
"""

import os
import shutil
from pathlib import Path

def cleanup_model_files(model_dir=None, keep_onnx_version='model.onnx'):
    """
    清理模型文件，只保留必需的ONNX模型
    
    Args:
        model_dir: 模型目录路径，如果为None则使用默认路径
        keep_onnx_version: 保留的ONNX模型版本
            - 'model.onnx': 原始精度模型（推荐，约170MB）
            - 'model_fp16.onnx': FP16精度模型（约88MB，精度略低）
            - 'model_quantized.onnx': 量化模型（约44MB，精度最低）
    """
    if model_dir is None:
        script_dir = Path(__file__).parent.absolute()
        model_dir = script_dir / "models" / "briaai" / "RMBG-1.4"
    else:
        model_dir = Path(model_dir)
    
    if not model_dir.exists():
        print(f"错误: 模型目录不存在: {model_dir}")
        return
    
    onnx_dir = model_dir / "onnx"
    if not onnx_dir.exists():
        print(f"错误: ONNX目录不存在: {onnx_dir}")
        return
    
    print("=" * 60)
    print("模型文件清理工具")
    print("=" * 60)
    print(f"模型目录: {model_dir}")
    print(f"保留的ONNX模型: {keep_onnx_version}")
    print()
    
    # 计算清理前的总大小
    total_size_before = sum(f.stat().st_size for f in model_dir.rglob('*') if f.is_file())
    total_size_before_mb = total_size_before / (1024 * 1024)
    
    # 要删除的文件和目录
    files_to_delete = [
        # PyTorch模型文件（很大，不需要）
        model_dir / "model.pth",
        model_dir / "model.safetensors",
        model_dir / "pytorch_model.bin",
        
        # 示例和文档文件
        model_dir / "example_inference.py",
        model_dir / "example_input.jpg",
        model_dir / "results.png",
        model_dir / "t4.png",
        model_dir / "README.md",
        model_dir / "requirements.txt",
        model_dir / "briarmbg.py",
        model_dir / "MyConfig.py",
        model_dir / "MyPipe.py",
        model_dir / "utilities.py",
        
        # 配置文件（PyTorch相关，不需要）
        model_dir / "config.json",
        model_dir / "preprocessor_config.json",
        model_dir / ".gitattributes",
        
        # 缓存目录（可以重新下载）
        model_dir / ".cache",
    ]
    
    # ONNX文件 - 删除不需要的版本
    onnx_files_to_keep = {
        'model.onnx': ['model.onnx'],
        'model_fp16.onnx': ['model_fp16.onnx'],
        'model_quantized.onnx': ['model_quantized.onnx'],
    }
    
    onnx_files_to_delete = []
    if keep_onnx_version in onnx_files_to_keep:
        keep_files = onnx_files_to_keep[keep_onnx_version]
        for onnx_file in onnx_dir.glob("*.onnx"):
            if onnx_file.name not in keep_files:
                onnx_files_to_delete.append(onnx_file)
    else:
        print(f"警告: 未知的ONNX版本 {keep_onnx_version}，保留所有ONNX文件")
    
    # 删除文件
    deleted_count = 0
    deleted_size = 0
    
    print("正在删除文件...")
    for item in files_to_delete:
        if item.exists():
            if item.is_dir():
                size = sum(f.stat().st_size for f in item.rglob('*') if f.is_file())
                shutil.rmtree(item)
                deleted_size += size
                deleted_count += 1
                print(f"  ✓ 删除目录: {item.name} ({size / (1024*1024):.2f} MB)")
            else:
                size = item.stat().st_size
                item.unlink()
                deleted_size += size
                deleted_count += 1
                print(f"  ✓ 删除文件: {item.name} ({size / (1024*1024):.2f} MB)")
    
    # 删除不需要的ONNX文件
    for onnx_file in onnx_files_to_delete:
        if onnx_file.exists():
            size = onnx_file.stat().st_size
            onnx_file.unlink()
            deleted_size += size
            deleted_count += 1
            print(f"  ✓ 删除ONNX文件: {onnx_file.name} ({size / (1024*1024):.2f} MB)")
    
    # 计算清理后的总大小
    total_size_after = sum(f.stat().st_size for f in model_dir.rglob('*') if f.is_file())
    total_size_after_mb = total_size_after / (1024 * 1024)
    saved_size_mb = deleted_size / (1024 * 1024)
    
    print()
    print("=" * 60)
    print("清理完成！")
    print("=" * 60)
    print(f"删除文件数: {deleted_count}")
    print(f"清理前总大小: {total_size_before_mb:.2f} MB")
    print(f"清理后总大小: {total_size_after_mb:.2f} MB")
    print(f"节省空间: {saved_size_mb:.2f} MB")
    print()
    print("保留的文件:")
    for item in sorted(model_dir.rglob('*')):
        if item.is_file():
            size_mb = item.stat().st_size / (1024 * 1024)
            rel_path = item.relative_to(model_dir)
            print(f"  - {rel_path} ({size_mb:.2f} MB)")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="清理模型文件，只保留必需的ONNX模型"
    )
    
    parser.add_argument(
        '--model-dir',
        help='模型目录路径（默认: ./models/briaai/RMBG-1.4）'
    )
    
    parser.add_argument(
        '--keep-onnx',
        choices=['model.onnx', 'model_fp16.onnx', 'model_quantized.onnx'],
        default='model.onnx',
        help='保留的ONNX模型版本（默认: model.onnx）'
    )
    
    args = parser.parse_args()
    
    try:
        cleanup_model_files(args.model_dir, args.keep_onnx)
        print("\n✓ 清理完成！程序仍然可以正常使用。")
    except Exception as e:
        print(f"\n✗ 错误: {e}")
        import traceback
        traceback.print_exc()
        import sys
        sys.exit(1)


if __name__ == "__main__":
    main()

