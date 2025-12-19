# 图片背景去除工具

使用 briaai/RMBG-1.4 模型自动去除图片背景的工具。支持GPU/CPU自动降级，可打包为exe文件供其他设备使用。

## 功能特点

- ✅ 优先使用GPU加速，无法使用时自动降级到CPU
- ✅ 模型下载到本地，支持离线使用
- ✅ 支持单张图片和批量处理
- ✅ 可打包为exe文件，无需Python环境即可运行
- ✅ 使用Conda环境管理，便于部署

## 环境要求

- **Python**: 3.10
- **Conda**: 已安装Anaconda或Miniconda
- **操作系统**: Windows / Linux / macOS

**重要说明**: 
- 本项目使用**ONNX Runtime**运行模型，**不需要安装PyTorch和torchvision**
- 如果你的GPU不支持CUDA（如AMD GPU、Intel集成显卡），直接使用CPU版本即可
- CPU版本完全可用，只是处理速度较慢

## 文件说明

```
py-remove-background/
├── remove_bg.py          # 主程序文件 - 图片背景去除核心功能
├── download_model.py     # 模型下载脚本 - 从Hugging Face下载RMBG-1.4模型
├── check_gpu.py          # GPU检查工具 - 检查GPU和CUDA支持情况
├── requirements.txt      # Python依赖列表 - 用于pip安装（默认CPU版本）
├── README.md            # 本说明文档
├── .gitignore           # Git忽略文件配置
└── models/              # 模型文件目录（运行download_model.py后生成）
    └── briaai/
        └── RMBG-1.4/
            └── model.onnx    # RMBG-1.4模型文件（约170MB）
```

### 文件详细说明

- **remove_bg.py**: 主程序，包含`BackgroundRemover`类，提供图片背景去除功能。支持命令行参数和Python API两种使用方式。

- **download_model.py**: 自动从Hugging Face Hub下载RMBG-1.4模型到本地，支持断点续传。

- **cleanup_model.py**: 理模型文件，只保留必需的ONNX模型文件。

- **check_gpu.py**: GPU检查工具，可以检查你的电脑是否支持CUDA，以及当前安装的ONNX Runtime版本。

- **requirements.txt**: Python依赖列表，可通过pip安装。包含所有必需的依赖包。


## 完整操作步骤

```bash
# 创建Conda环境
conda create -n rmbg_env python=3.10

# 激活Conda环境
conda activate rmbg_env

# 安装依赖（requirements.txt默认使用CPU版本，适合大多数用户）
pip install -r requirements.txt
# 如果你的NVIDIA GPU支持CUDA，想使用GPU加速，安装完上面后执行：
# pip install onnxruntime-gpu>=1.16.0
# pip uninstall onnxruntime  # 卸载CPU版本


# 检查GPU支持（可选）
python check_gpu.py

# 下载模型
python download_model.py

# 删除模型中用不到的文件
python cleanup_model.py

# 使用
# 激活环境（每次使用前）
conda activate rmbg_env

# 单张图片处理 指定输出文件路径（使用 -o 参数）
python remove_bg.py input.jpg -o output.png

# 批量处理多张图片，输出到指定目录
python remove_bg.py image1.jpg image2.jpg image3.jpg --output-dir ./results

# 处理当前目录所有jpg文件
python remove_bg.py *.jpg --output-dir ./results

# 处理png文件
python remove_bg.py *.png --output-dir ./results
```


## 打包为EXE文件


```bash
# 激活环境
conda activate rmbg_env
# 确保环境已激活并安装了PyInstaller

# 打包为单个exe文件 -使用时需要把models移动到同级目录
pyinstaller --onefile --name remove_bg remove_bg.py

# 包含模型文件（Windows）
pyinstaller --onefile --add-data "models;models" --name remove_bg remove_bg.py

# 包含模型文件（Linux/Mac）
pyinstaller --onefile --add-data "models:models" --name remove_bg remove_bg.py

# 使用exe
remove_bg.exe input.jpg -o output.png
```

打包完成后，exe文件位于 `dist/remove_bg.exe`（或 `dist/remove_bg`）。



## 常用命令总结

```bash
# 创建环境
conda create -n rmbg_env python=3.10

# 激活环境
conda activate rmbg_env

# 退出环境
conda deactivate

# 删除环境（如需重新安装）
conda env remove -n rmbg_env

# 查看所有环境
conda env list
```


## 常见问题

### Q1: 模型下载失败怎么办？

**解决方案**:
1. 检查网络连接，确保可以访问Hugging Face
2. 登录Hugging Face账号：
   ```bash
   huggingface-cli login
   ```
3. 手动下载：访问 [RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4)，下载 `model.onnx` 到 `models/briaai/RMBG-1.4/` 目录

### Q2: 为什么有GPU但还是使用CPU？

**原因**: 程序显示"未检测到CUDA"通常是因为安装了CPU版本的ONNX Runtime。

**解决步骤**:

1. **首先检查你的GPU类型**：
   ```bash
   # 运行检查脚本
   python check_gpu.py
   ```
   或者手动检查：
   ```bash
   # 检查NVIDIA GPU（如果支持CUDA会显示信息）
   nvidia-smi
   ```

2. **检查当前安装的ONNX Runtime版本**：
   ```python
   import onnxruntime as ort
   print("ONNX Runtime版本:", ort.__version__)
   print("可用的执行提供程序:", ort.get_available_providers())
   # 如果只显示 ['CPUExecutionProvider']，说明安装的是CPU版本
   ```

3. **如果确认是NVIDIA GPU且支持CUDA**，需要安装GPU版本：
   ```bash
   # 卸载CPU版本
   pip uninstall onnxruntime
   
   # 安装GPU版本
   pip install onnxruntime-gpu>=1.16.0
   ```

4. **验证安装**：
   ```python
   import onnxruntime as ort
   print(ort.get_available_providers())
   # 应该看到: ['CUDAExecutionProvider', 'CPUExecutionProvider']
   ```

**注意**:
- 只有**NVIDIA GPU**支持CUDA加速
- **重要**: `onnxruntime-gpu` **只能**在NVIDIA GPU上使用，不支持AMD GPU或Intel集成显卡
- 如果你的GPU不支持CUDA，**无法使用**`onnxruntime-gpu`，必须使用CPU版本（`onnxruntime`）
- 即使使用CPU版本，程序也能正常工作，只是处理速度较慢（通常慢10-50倍）
- 如果GPU不支持CUDA或未安装驱动，程序会自动降级到CPU，这是正常的

### Q3: 打包的exe文件很大？

**说明**: 这是正常的，exe文件包含了：
- Python解释器
- 所有依赖库（ONNX Runtime、PIL、numpy等）
- 程序代码

**优化方法**:
1. 使用 `--onedir` 模式（会生成多个文件，但可共享库文件）
2. 使用UPX压缩（需单独安装UPX工具）
3. 分离模型文件（推荐，已在build.spec中配置）

### Q4: 打包后运行时提示缺少模型文件？

**解决方案**:
确保模型文件与exe在同一目录结构：
```
your_folder/
  ├── remove_bg.exe
  └── models/
      └── briaai/
          └── RMBG-1.4/
              └── model.onnx
```

### Q5: Conda环境激活失败？

**Windows PowerShell**:
```powershell
# 如果报错，需要先初始化
conda init powershell
# 然后重启PowerShell
```

**Linux/Mac**:
```bash
# 确保conda已初始化
conda init bash
# 或
conda init zsh
```

### Q6: 处理图片时内存不足？

**解决方案**:
1. 减小输入图片尺寸
2. 使用CPU模式（GPU显存可能不足）
3. 分批处理大量图片

## 性能优化建议

1. **使用GPU**: 确保安装了CUDA和onnxruntime-gpu，GPU处理速度比CPU快10-50倍
2. **批量处理**: 使用 `process_batch` 方法批量处理，避免重复加载模型
3. **图片尺寸**: 模型会自动resize到1024x1024，原始大图会占用更多内存

## 许可证

本项目使用MIT许可证。

RMBG-1.4模型遵循其原始许可证，详见 [Hugging Face模型页面](https://huggingface.co/briaai/RMBG-1.4)。

## 参考资源

- [RMBG-1.4 模型主页](https://huggingface.co/briaai/RMBG-1.4)
- [ONNX Runtime 文档](https://onnxruntime.ai/docs/)
- [PyInstaller 文档](https://www.pyinstaller.org/documentation.html)
- [Conda 用户指南](https://docs.conda.io/projects/conda/en/latest/user-guide/)

## 更新日志

- **v1.0.0**: 初始版本，支持GPU/CPU自动降级，模型本地化，exe打包

---

如有问题或建议，欢迎提交Issue或Pull Request。