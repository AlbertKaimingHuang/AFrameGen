# AFrameGen

用前后两帧生成中间帧，并与真实中间帧对比的视频插帧工具。这是 Computer Vision 26Fall 课程项目 "Video Frame Generation for Games" 的代码。

| 方法 | 对应任务 | 代码 |
|---|---|---|
| Frame Average | Task 1 | `framegen.frame_average` |
| Optical Flow：双向 DIS 光流，变形到中间时刻后等权融合 | Task 2 | `framegen.optical_flow_based` |
| Flow + Occlusion：在上一方法的基础上，按光度误差调整融合权重 | Task 3 | `framegen.occlusion_aware` |
| Flow + Occ. + HUD：在上一方法的基础上，让固定在屏幕上的 HUD 保持原位 | 课程要求之外的扩展 | `framegen.hud_aware` |
| RIFE：预训练模型 | Task 4 | `rife.py` |

Task 5 的评估由 `evaluate.py` 完成。

## 环境

- Python 3.10 或更高版本。已在 Windows 11 上用 Python 3.10、3.12 和 3.13 运行，尚未在 macOS 和 Linux 上测试。
- 图形界面需要 tkinter，Windows 的官方 Python 安装包自带。
- 除 RIFE 外的方法只用 CPU。RIFE 可以用 CPU，也可以用 NVIDIA GPU。

## 安装

```
git clone https://github.com/AlbertKaimingHuang/AFrameGen.git
cd AFrameGen
python -m venv .venv
```

激活虚拟环境：

- Windows PowerShell：`.venv\Scripts\Activate.ps1`
- macOS / Linux：`source .venv/bin/activate`

安装依赖：

```
python -m pip install -r requirements.txt
```

### RIFE（可选）

不安装也能使用其他方法，程序会自动跳过 RIFE。

1. 按 [pytorch.org](https://pytorch.org/get-started/locally/) 的说明安装 PyTorch，只需要 `torch`。要用 GPU 时，请在该页面选择对应的 CUDA 版本。测试时使用的是 PyTorch 2.11.0（CUDA 12.8）。
2. 下载权重，把 `flownet.pkl` 放到 `weights/rife/flownet.pkl`。下载地址和校验值见 [third_party/rife/SOURCE.md](third_party/rife/SOURCE.md)。

## 图形界面

```
python main.py
```

点击 "Select Video" 选择视频，在右上角选择输出帧率和插帧方法。界面同时显示前后两个输入帧、生成结果和真实帧。

| 按键 | 作用 |
|---|---|
| 空格 | 播放 / 暂停 |
| ← / → | 上一帧 / 下一帧 |
| Home / End | 跳到开头 / 结尾 |
| Ctrl+O（macOS 为 Command+O） | 打开视频 |

光流方法在高分辨率下较慢，播放时会跳帧。

## 复现评估

### 准备视频

需要一段 60 fps 的游戏录像，其中有至少 61 个连续帧满足：

- 画面有明显运动，没有切镜；
- 录制时没有开启插帧（如 DLSS 帧生成）。

脚本会对帧率不符、重复帧和疑似切镜给出警告，但无法判断录像是否开过插帧。

### 运行

```
python evaluate.py 视频路径 --start 起始帧
```

| 参数 | 含义 | 默认值 |
|---|---|---|
| `--start` | 片段在原视频中的起始帧 | 0 |
| `--width` | 宽度上限，超过时等比缩小 | 640 |
| `--out` | 输出目录 | `output` |
| `--example` | 图中典型帧的帧号，1–59 的奇数 | PSNR 居中的一帧 |
| `--loops` | 对比视频的循环次数 | 5 |

### 评估方法

- 取 61 个连续帧，编号 0–60。31 个偶数帧作为输入，30 个奇数帧只用于评估。所有方法使用相同的输入和分辨率。
- PSNR 在视频编码之前计算：RGB 归一化到 [0, 1] 并截断，对每个生成帧计算 −10 log₁₀(MSE)，再取 30 帧的平均值。
- 耗时是预热 5 次后 30 帧的平均值，包含光流估计和 GPU 传输，不含模型加载和读写。
- 有 GPU 时，RIFE 会另测一次 CPU 耗时，便于与只用 CPU 的方法比较。

### 输出

| 文件 | 内容 |
|---|---|
| `summary.md` | 平均 PSNR 和耗时表，附硬件、分辨率和帧号 |
| `psnr.csv` | 每个生成帧的 PSNR |
| `task1_example.png` | 输入帧、帧平均结果和真实帧 |
| `task2_flow.png` | 双向光流、变形结果和插帧结果 |
| `task3_reliability.png` | 可靠性图，以及与 Task 2 的局部对比 |
| `hud_weight.png` | HUD 处理的静止权重，以及与 Task 3 的局部对比 |
| `task5_crops.png` | 典型帧和失败案例的局部对比 |
| `comparison.mp4` | 60 fps 对比视频 |

### 报告使用的片段

**待补充：** 视频来源、`--start` 的取值、运行命令和结果。目前只用合成视频测试过代码，还没有真实游戏录像的结果。

## 文件结构

```
main.py            图形界面
video.py           视频读取、定位和输出帧率
filmstrip.py       缩略图时间轴
framegen.py        Task 1–3 的插帧方法和 HUD 处理
rife.py            Task 4：调用 RIFE
evaluate.py        Task 5：评估、作图和对比视频
third_party/rife/  RIFE 官方推理代码（未修改）
```

## 第三方代码与 AI 使用

- RIFE 的模型代码来自 [hzwer/ECCV2022-RIFE](https://github.com/hzwer/ECCV2022-RIFE)，MIT 许可证，见 [third_party/rife/LICENSE](third_party/rife/LICENSE)。
- 光流估计和图像重采样使用 OpenCV，变形坐标的计算和融合由本项目实现。
- 部分代码由 AI 工具（Codex 和 Claude）编写，已在源码注释中标出。

本项目使用 MIT 许可证，见 [LICENSE](LICENSE)。
