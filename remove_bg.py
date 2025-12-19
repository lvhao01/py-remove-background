#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
图片背景去除工具 - 使用 RMBG-1.4 模型
支持GPU/CPU自动降级，使用本地模型文件
"""

import os
import sys
import io
import argparse
import time
import numpy as np
from PIL import Image
import onnxruntime as ort
from pathlib import Path


def _setup_stdio_encoding():
    """
    将 stdout/stderr 统一设置为 UTF-8，避免在不同代码页（如 GBK）下输出 JSON 时编码报错。
    对于 Node / Electron 这种通过管道读取输出的场景，也能稳定得到 UTF-8 文本。
    """
    try:
        # Python 3.7+ 推荐写法
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        # 兼容更老版本或某些嵌入环境
        try:
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
            sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
        except Exception:
            # 实在不行就保持默认编码，交给外部环境处理
            pass


_setup_stdio_encoding()


class BackgroundRemover:
    def __init__(self, model_path=None):
        """
        初始化背景去除器
        
        Args:
            model_path: 模型文件路径，如果为None则使用默认路径
        """
        self.logs = []  # 收集日志信息
        if model_path is None:
            # 获取基础目录路径
            # PyInstaller打包后，需要特殊处理路径
            if getattr(sys, 'frozen', False):
                # 打包后的exe环境
                # sys.executable 是exe文件的路径
                # sys._MEIPASS 是临时解压目录（打包的资源在这里）
                exe_dir = Path(sys.executable).parent.absolute()
                temp_dir = Path(getattr(sys, '_MEIPASS', exe_dir))
                
                # 优先查找exe所在目录的models文件夹（用户可以手动放置）
                # 然后查找打包进去的models文件夹（临时目录）
                possible_base_dirs = [
                    exe_dir / "models" / "briaai" / "RMBG-1.4",
                    temp_dir / "models" / "briaai" / "RMBG-1.4",
                ]
            else:
                # 普通Python脚本环境
                script_dir = Path(__file__).parent.absolute()
                possible_base_dirs = [
                    script_dir / "models" / "briaai" / "RMBG-1.4",
                ]
            
            # 尝试多个可能的路径
            model_path = None
            for base_model_dir in possible_base_dirs:
                # 尝试直接路径和onnx子目录
                possible_paths = [
                    base_model_dir / "model.onnx",  # 直接路径
                    base_model_dir / "onnx" / "model.onnx",  # onnx子目录
                ]
                
                # 检查路径是否存在
                for path in possible_paths:
                    if path.exists():
                        model_path = path
                        break
                
                if model_path:
                    break
                
                # 如果还没找到，在整个目录树中搜索
                if base_model_dir.exists():
                    for root, dirs, files in os.walk(base_model_dir):
                        if "model.onnx" in files:
                            model_path = Path(root) / "model.onnx"
                            break
                
                if model_path:
                    break
            
            if model_path is None:
                # 构造友好的错误信息
                if getattr(sys, 'frozen', False):
                    exe_dir = Path(sys.executable).parent.absolute()
                    error_msg = (
                        f"模型文件不存在。\n"
                        f"请将模型文件放置在以下任一位置：\n"
                        f"  1. {exe_dir / 'models' / 'briaai' / 'RMBG-1.4' / 'onnx' / 'model.onnx'}\n"
                        f"  2. 或使用 --model 参数指定模型路径\n"
                        f"  3. 或运行 python download_model.py 下载模型"
                    )
                else:
                    error_msg = (
                        f"模型文件不存在于: {possible_base_dirs[0]}\n"
                        f"请先运行 python download_model.py 下载模型"
                    )
                raise FileNotFoundError(error_msg)
        
        self.model_path = Path(model_path)
        
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"模型文件不存在: {self.model_path}\n"
                f"请先运行 python download_model.py 下载模型"
            )
        
        self.session = self._load_model()
    
    def _load_model(self):
        """加载模型，优先使用GPU"""
        # 检测可用的执行提供程序
        available_providers = ort.get_available_providers()
        
        # 优先使用CUDA，如果不可用则使用CPU
        providers = []
        if 'CUDAExecutionProvider' in available_providers:
            try:
                # 尝试创建CUDA provider
                providers.append('CUDAExecutionProvider')
                # 仅使用普通文本，避免特殊符号在部分编码下无法显示
                self.logs.append("检测到CUDA，将使用GPU加速")
            except Exception as e:
                self.logs.append(f"CUDA不可用: {e}，将使用CPU")
                providers.append('CPUExecutionProvider')
        else:
            self.logs.append("未检测到CUDA，将使用CPU")
            providers.append('CPUExecutionProvider')
        
        # 加载ONNX模型
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_options,
            providers=providers
        )
        
        self.logs.append(f"模型加载成功: {self.model_path}")
        self.logs.append(f"使用执行提供程序: {session.get_providers()}")
        
        return session
    
    def preprocess_image(self, image_path):
        """
        预处理图像
        
        Args:
            image_path: 输入图像路径
            
        Returns:
            tuple: (预处理后的图像数组, 原始图像对象, 原始尺寸)
        """
        # 读取图像
        image = Image.open(image_path).convert('RGB')
        original_size = image.size
        original_image = image.copy()
        
        # 调整大小为1024x1024（RMBG-1.4模型要求）
        image = image.resize((1024, 1024), Image.Resampling.LANCZOS)
        
        # 转换为numpy数组并归一化
        img_array = np.array(image).astype(np.float32) / 255.0
        
        # 转换为CHW格式 (Channel, Height, Width)
        img_array = np.transpose(img_array, (2, 0, 1))
        
        # 添加batch维度: (1, 3, 1024, 1024)
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array, original_image, original_size
    
    def remove_background(self, image_path, output_path=None, return_image=False):
        """
        去除图像背景
        
        Args:
            image_path: 输入图像路径
            output_path: 输出图像路径（可选）
            return_image: 是否返回PIL图像对象
            
        Returns:
            PIL.Image或None: 如果return_image=True则返回图像对象
        """
        start_time = time.time()
        self.logs.append(f"正在处理: {image_path}")
        
        # 预处理图像
        preprocess_start = time.time()
        img_array, original_image, original_size = self.preprocess_image(image_path)
        preprocess_time = time.time() - preprocess_start
        
        # 获取模型输入名称
        input_name = self.session.get_inputs()[0].name
        
        # 运行推理
        inference_start = time.time()
        self.logs.append("正在进行推理...")
        outputs = self.session.run(None, {input_name: img_array})
        inference_time = time.time() - inference_start
        
        # 获取输出mask (1, 1, 1024, 1024)
        mask = outputs[0]
        
        # 后处理mask
        mask = mask[0, 0]  # 移除batch和channel维度，得到 (1024, 1024)
        
        # 将mask调整回原始尺寸（在归一化前调整，保持精度）
        mask_pil = Image.fromarray((mask * 255).astype(np.uint8), mode='L')
        mask_pil = mask_pil.resize(original_size, Image.Resampling.LANCZOS)
        mask_array = np.array(mask_pil).astype(np.float32) / 255.0
        
        # 二值化阈值处理（可选，也可以保留软边缘）
        mask_array = (mask_array > 0.5).astype(np.uint8) * 255
        
        # 应用mask到原图
        original_rgba = original_image.convert('RGBA')
        result_array = np.array(original_rgba)
        
        # 将mask作为alpha通道
        result_array[:, :, 3] = mask_array
        
        result_image = Image.fromarray(result_array, 'RGBA')
        
        # 保存结果
        save_start = time.time()
        if output_path:
            result_image.save(output_path)
            save_time = time.time() - save_start
            # 仅使用普通文本，避免特殊符号在部分编码下无法显示
            self.logs.append(f"结果已保存: {output_path}")
        else:
            save_time = 0
        
        # 计算总耗时
        total_time = time.time() - start_time
        
        # 记录耗时信息
        self.logs.append(f"处理耗时: {total_time:.2f}秒")
        self.logs.append(f"   预处理: {preprocess_time:.2f}秒")
        self.logs.append(f"   模型推理: {inference_time:.2f}秒")
        if save_time > 0:
            self.logs.append(f"   保存文件: {save_time:.2f}秒")
        
        if return_image:
            return result_image
        
        return None
    
    def process_batch(self, image_paths, output_dir=None):
        """
        批量处理图像
        
        Args:
            image_paths: 图像路径列表
            output_dir: 输出目录（可选）
        """
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        
        batch_start_time = time.time()
        success_count = 0
        failed_count = 0
        
        for i, img_path in enumerate(image_paths, 1):
            self.logs.append(f"\n[{i}/{len(image_paths)}] 处理中...")
            try:
                img_path = Path(img_path)
                
                if output_dir:
                    output_path = output_dir / f"{img_path.stem}_nobg.png"
                else:
                    output_path = img_path.parent / f"{img_path.stem}_nobg.png"
                
                self.remove_background(str(img_path), str(output_path))
                success_count += 1
            except Exception as e:
                self.logs.append(f"处理失败 {img_path}: {e}")
                failed_count += 1
        
        # 记录批量处理总耗时
        total_batch_time = time.time() - batch_start_time
        self.logs.append(f"\n{'='*60}")
        self.logs.append(f"批量处理完成: 成功 {success_count} 张, 失败 {failed_count} 张")
        self.logs.append(f"总耗时: {total_batch_time:.2f}秒")
        if success_count > 0:
            self.logs.append(f"平均每张: {total_batch_time/success_count:.2f}秒")
        self.logs.append(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(
        description="使用 RMBG-1.4 模型去除图片背景",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 处理单张图片（自动命名输出文件）
  python remove_bg.py input.jpg
  
  # 处理单张图片（指定输出文件）
  python remove_bg.py input.jpg -o output.png
  
  # 批量处理（输出到指定目录）
  python remove_bg.py input1.jpg input2.jpg --output-dir ./results
        """
    )
    
    parser.add_argument(
        'input',
        nargs='*',
        help='输入图像路径（可以是多个文件用于批量处理）'
    )
    
    parser.add_argument(
        '-o', '--output',
        help='输出图像路径（单文件模式）'
    )
    
    parser.add_argument(
        '--output-dir',
        help='输出目录（批量处理模式）'
    )
    
    parser.add_argument(
        '--model',
        help='模型文件路径（默认: ./models/briaai/RMBG-1.4/model.onnx）'
    )
    
    args = parser.parse_args()
    
    # 检查输入
    if not args.input:
        parser.print_help()
        return
    
    remover = None
    try:
        # 初始化背景去除器
        remover = BackgroundRemover(args.model)
        
        # 处理图像
        result = {}
        
        if len(args.input) == 1 and args.output:
            # 单文件模式，指定输出
            output_path = Path(args.output).absolute()
            remover.remove_background(args.input[0], str(output_path))
            result = {
                "success": True,
                "input": str(Path(args.input[0]).absolute()),
                "output": str(output_path),
                "error": None,
                "logs": remover.logs
            }
        elif len(args.input) == 1 and not args.output:
            # 单文件模式，自动命名输出
            input_path = Path(args.input[0])
            output_path = input_path.parent / f"{input_path.stem}_nobg.png"
            remover.remove_background(str(input_path), str(output_path))
            result = {
                "success": True,
                "input": str(input_path.absolute()),
                "output": str(output_path.absolute()),
                "error": None,
                "logs": remover.logs
            }
        else:
            # 批量处理模式
            remover.process_batch(args.input, args.output_dir)
            result = {
                "success": True,
                "inputs": [str(Path(p).absolute()) for p in args.input],
                "output_dir": str(Path(args.output_dir).absolute()) if args.output_dir else None,
                "error": None,
                "logs": remover.logs
            }
        
        # 默认输出JSON格式（便于程序调用）
        # 这里使用 ensure_ascii=False，直接输出 UTF-8 中文，stdout/stderr 已强制为 UTF-8
        import json
        print(json.dumps(result, ensure_ascii=False, indent=2))
        
    except FileNotFoundError as e:
        error_result = {
            "success": False,
            "error": str(e),
            "input": str(Path(args.input[0]).absolute()) if args.input else None,
            "output": None,
            "logs": remover.logs if remover else []
        }
        import json
        print(json.dumps(error_result, ensure_ascii=False, indent=2), file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        error_result = {
            "success": False,
            "error": str(e),
            "input": str(Path(args.input[0]).absolute()) if args.input else None,
            "output": None,
            "logs": remover.logs if remover else []
        }
        import json
        import traceback
        error_result["traceback"] = traceback.format_exc()
        print(json.dumps(error_result, ensure_ascii=False, indent=2), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

