#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
检查GPU和CUDA支持情况的工具脚本
"""

import sys

def check_onnxruntime():
    """检查ONNX Runtime的GPU支持"""
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        
        print("=" * 60)
        print("ONNX Runtime 检查")
        print("=" * 60)
        print(f"已安装版本: {ort.__version__}")
        print(f"可用的执行提供程序: {providers}")
        
        if 'CUDAExecutionProvider' in providers:
            print("\n✓ 支持CUDA GPU加速")
            print("  可以使用 onnxruntime-gpu 获得更好的性能")
        else:
            print("\nℹ 仅支持CPU执行")
            print("  当前使用的是CPU版本（onnxruntime）")
            print("  如果你的NVIDIA GPU支持CUDA，可以安装 onnxruntime-gpu")
        
        return providers
    except ImportError:
        print("✗ 未安装 onnxruntime")
        print("  请先安装: pip install onnxruntime")
        return None

def check_nvidia():
    """检查NVIDIA GPU"""
    print("\n" + "=" * 60)
    print("NVIDIA GPU 检查")
    print("=" * 60)
    
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi'], 
                              capture_output=True, 
                              text=True, 
                              timeout=5)
        if result.returncode == 0:
            print("✓ 检测到NVIDIA驱动")
            lines = result.stdout.split('\n')
            for line in lines[:10]:  # 显示前10行
                if line.strip():
                    print(f"  {line}")
            print("\n提示: 如果显示CUDA版本，说明支持CUDA")
            return True
        else:
            print("ℹ nvidia-smi 命令执行失败")
            return False
    except FileNotFoundError:
        print("ℹ 未找到 nvidia-smi 命令")
        print("  可能原因:")
        print("  1. 没有NVIDIA显卡")
        print("  2. 未安装NVIDIA驱动")
        print("  3. 使用的是AMD或Intel显卡")
        return False
    except subprocess.TimeoutExpired:
        print("ℹ nvidia-smi 命令超时")
        return False
    except Exception as e:
        print(f"ℹ 检查出错: {e}")
        return False

def main():
    print("\n" + "=" * 60)
    print("GPU/CUDA 支持检查工具")
    print("=" * 60 + "\n")
    
    # 检查ONNX Runtime
    providers = check_onnxruntime()
    
    # 检查NVIDIA GPU
    has_nvidia = check_nvidia()
    
    # 给出建议
    print("\n" + "=" * 60)
    print("建议")
    print("=" * 60)
    
    if providers and 'CUDAExecutionProvider' in providers:
        print("✓ 你的环境已支持GPU加速，无需额外配置")
    elif has_nvidia:
        print("💡 检测到NVIDIA显卡，但当前使用CPU版本")
        print("   如果想使用GPU加速，可以安装:")
        print("   pip install onnxruntime-gpu>=1.16.0")
        print("   pip uninstall onnxruntime")
    else:
        print("✓ 当前使用CPU版本是合适的")
        print("   你的电脑没有NVIDIA GPU或GPU不支持CUDA")
        print("   继续使用CPU版本即可，程序会自动处理")
    
    print("\n提示: 即使使用CPU版本，程序也能正常工作，只是速度较慢")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n已取消")
        sys.exit(0)
    except Exception as e:
        print(f"\n✗ 发生错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

