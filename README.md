$$
\Large{\color{red}\text{该源码未包含模型，若需训好的模型请下载 release。}}
$$

# 中国车牌检测、透视矫正与识别系统

基于 **YOLOv8 车牌检测 + 全颜色通用 4 角点透视矫正 (`PlateCornerNet`) + SE-ResNet-CRNN (`PlateCRNN v2`)** 的端到端中国车牌检测与识别系统，提供命令行工具、ONNX Runtime 零 PyTorch 依赖推理管道以及 **PyQt6 三栏式桌面 GUI**（支持单文件 EXE 独立分发）。

---

## 核心特性

- **三阶段高精度识别流水线**
  1. **车牌检测（YOLOv8）**：支持单图多车牌检测，内置大车牌切半重叠框自动合并与嵌套框抑制。
  2. **全颜色通用 4 角点透视矫正（`PlateCornerNet`）**：采用 CoordConv + SE-ResNet 轻量网络回归车牌 4 角点并执行 `warpPerspective` 拉正；训练时采用全范围色相旋转、随机反色（模拟深底白字）、通道置换与灰度化等去颜色化增强，可通吃蓝牌、绿牌、黄牌、黑牌等各类单层车牌，并对双层牌或异常四边形自动安全回退。
  3. **字符与类型联合识别（`PlateCRNN v2`）**：`48×168` 高水平分辨率输入 + SE 通道注意力 + BiLSTM-CTC + 车牌类型分类头，支持 74 个车牌字符（含 31 省简称及港/澳/学/挂/使/领/临）及 7 类车牌类型（普通蓝牌、新能源小型车、新能源大型车、单层黄牌、双层黄牌、拖拉机绿牌、黑色车牌）。
- **推理增强与后处理**
  - **带中国车牌语法先验的 CTC Prefix Beam Search**：有效避免贪心解码导致的漏字（如 `京Q56789` 漏 `Q`）或多字问题。
  - **暗蓝牌 HSV 色彩校验**：结合车牌内部背景 HSV 分布与通道差值，根治暗光深蓝牌被误判为黑色车牌的问题。
  - **自适应多视角 TTA**：仅在低置信度或异常长度难例上自动触发（原图 / 紧裁去边框 / CLAHE 对比度增强+锐化），兼顾速度与精度。
- **PyQt6 三栏式桌面应用（零 PyTorch 依赖）**
  - **左侧**：图片文件列表，支持「打开目录」递归扫描子目录、拖放文件夹/多图、关键字实时过滤、清空列表、上一张/下一张及键盘方向键切换，内置快速切图防卡顿队列。
  - **中间**：原图与检测框选自适应画布，可一键开关框选与车牌号叠加显示。
  - **右侧**：识别结果卡片列表，展示透视拉正后的裁剪图、车牌号一键复制、车牌类型、识别/检测置信度与坐标尺寸。

---

## 项目结构

```text
.
├── src/
│   ├── detector.py          # YOLOv8 车牌检测器与中文标注绘制
│   ├── rectifier.py         # PlateCornerNet 4 角点透视矫正网络（PyTorch）
│   ├── recognizer.py        # PlateCRNN v2 字符与车牌类型识别网络（PyTorch）
│   ├── postprocess.py       # 纯 NumPy/OpenCV 后处理（CTC Beam Search、色彩校验、TTA、透视变换、框合并）
│   ├── pipeline.py          # PyTorch 端到端流水线（检测 -> 矫正 -> 识别）
│   └── onnx_pipeline.py     # ONNX Runtime 独立推理流水线（GUI 与 EXE 使用）
├── scripts/
│   ├── download_weights.py  # 检测器预训练权重下载脚本
│   └── export_onnx.py       # 导出检测 / 矫正 / 识别三模型至 ONNX
├── weights/
│   ├── license_plate_detector.pt / .onnx   # YOLOv8 车牌检测权重
│   ├── plate_rectifier.pt / .onnx          # PlateCornerNet 四角点矫正权重
│   ├── plate_recognizer.pt / .onnx         # PlateCRNN v2 车牌识别权重
│   └── plate_recognizer_meta.json          # 字符表与输入尺寸元数据
├── detect_plates.py         # 命令行：仅检测并绘制车牌框
├── recognize_plates.py      # 命令行：端到端检测、矫正与识别
├── train_recognizer.py      # 训练脚本：在 CBLPRD-330k 上训练 PlateCRNN v2
├── train_rectifier.py       # 训练脚本：在 CCPD2020 上训练全颜色通用 PlateCornerNet
├── gui_app.py               # PyQt6 三栏式桌面 GUI 程序
├── LicensePlateRecognizer.spec  # PyInstaller 单文件 EXE 打包配置
├── requirements.txt         # Python 依赖列表
├── test_report.md           # 200 张独立测试集全量实测报告（含微调前后对比）
├── report/
│   ├── project_report.tex   # 完整中文 LaTeX 技术文档与实测报告源码
│   ├── project_report.pdf   # 编译成品 PDF（14 页，含架构图与实测图表）
│   └── figures/             # 高分辨率评测图表与可视化案例
└── README.md
```

---

## 快速开始

### 1. 直接运行单文件可执行程序（无需安装 Python）

Windows 用户可直接双击运行打包好的独立可执行文件：

```text
dist/LicensePlateRecognizer.exe
```

支持命令行自检模式：

```powershell
.\dist\LicensePlateRecognizer.exe --self-test path\to\image.jpg
```

### 2. 从源码运行

建议使用 Python 3.10+ 环境：

```bash
pip install -r requirements.txt
```

#### 启动桌面 GUI

```bash
python gui_app.py
```

#### 命令行批量识别

```bash
python recognize_plates.py --source samples --output outputs/recognize --save-crops --save-json
```

常用参数：
- `--source`：单张图片路径或图片目录
- `--conf`：检测置信度阈值（默认 `0.25`）
- `--imgsz`：YOLO 推理分辨率（默认 `960`）
- `--save-crops`：保存裁剪/拉正后的车牌子图
- `--save-json`：导出结构化 JSON 结果

#### 命令行仅检测

```bash
python detect_plates.py --source samples --output outputs/detect --save-crops --save-json
```

---

## 模型训练与重新打包

### 训练识别模型（CBLPRD-330k）

```bash
python train_recognizer.py --data-root CBLPRD-330k_v1 --epochs 10 --batch-size 256 --output weights/plate_recognizer.pt
```

### 训练 4 角点透视矫正模型（CCPD2020）

```bash
python train_rectifier.py --data-root ccpd_green --epochs 45 --batch-size 128 --output weights/plate_rectifier.pt
```

### 导出 ONNX 模型

```bash
python scripts/export_onnx.py
```

### 使用 PyInstaller 打包单文件 EXE

```bash
pyinstaller --clean -y LicensePlateRecognizer.spec
```

生成的可执行程序位于 `dist/LicensePlateRecognizer.exe`（已内嵌 `onnxruntime` 与全部 3 个 ONNX 权重文件，开箱即用）。

---

## 评测性能

### 1. CBLPRD-330k 验证集（17,105 张）
- **整牌完全匹配准确率**：`99.72%`（微调前 `99.71%`）
- **字符准确率**：`99.95%`
- **车牌类型准确率**：`100.00%`

### 2. CCPD2020 (`ccpd_green`) 全量端到端验证（6,007 张）

| 数据集 | 端到端检测召回 (`@IoU≥0.5`) | 端到端检测精确率 | 检出车牌整牌识别率 (`Rec \| Det`) | 端到端整牌准确率 | 端到端字符准确率 | 新能源类型准确率 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ccpd_green/val`** (1,001 张) | `98.10%` | `99.39%` | **`91.45%`** | **`89.71%`** | `96.72%` | `99.90%` |
| **`ccpd_green/test`** (5,006 张) | `92.51%` | `97.23%` | **`92.70%`** | **`85.76%`** | `91.04%` | `99.57%` |

### 3. 200 张多类型独立测试集（含 90 张 CCPD2019 `challenge`/`fn` 困难蓝牌）

| 版本与后端 | 检测召回 (`@IoU≥0.5`) | 高精度定位 (`@IoU≥0.7`) | 全量平均 IoU | 端到端整牌准确率 (192张) | 端到端字符准确率 | 绿牌召回 / 整牌 (95张) | 单图耗时 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| v1.0 基线 (PyTorch GPU) | `88.50%` | `80.00%` | `0.727` | `71.88%` | `85.24%` | `100%` / `96.70%` | `72.4 ms` |
| **v2.0 微调 (PyTorch GPU)** | **`94.00%`** (`+5.5%`) | **`92.00%`** (`+12.0%`) | **`0.820`** | **`73.44%`** | **`90.46%`** | **`100%` / `96.70%`** | **`52.3 ms`** |
| **v2.0 微调 (ONNX CPU)** | **`94.00%`** (`+5.5%`) | **`92.00%`** (`+12.0%`) | **`0.821`** | **`73.96%`** | **`90.53%`** | **`100%` / `96.70%`** | **`984.9 ms`** |

> 完整原理、调优复盘与实测报告请参阅 [test_report.md](test_report.md) 及 14 页 LaTeX 技术文档 [report/project_report.pdf](report/project_report.pdf)。
