# Feedforward-Reconstruction

[观看或下载会议室漫游视频](video/room-tour.mp4) · 1080p · 30 fps · 40 秒 · 无字幕、无音轨

本项目使用 Insta360 X5 与 Livox MID-360 的同步采集数据重建室内场景。主实验用 MapAnything 比较纯 RGB 与稀疏深度辅助的前馈重建。扩展部分利用扫描轨迹和局部曲面拟合改善几何，再对当前房间做 3D Gaussian Splatting 优化。视频开头从点云切换到高斯渲染，随后沿八段虚拟相机轨迹漫游。

## 源码入口

- [主重建流程](Room3D/reproduce/run.py) 包括采集解码、同步、标定、位姿估计、前馈推理与点云融合。
- [高分辨率几何与 3DGS](Room3D_HD/code/run.py) 包含训练、评估和模型导出。渲染器见 [PyTorch 投影](Room3D_HD/code/raster.py) 与 [CUDA 光栅化](Room3D_HD/code/splat.cu)。
- [无字版视频脚本](Room3D_HD/code/movie_clean.py) 使用 [相机轨迹](Room3D_HD/code/tour.py) 和 FFmpeg 的 NVENC 编码器。

## 本地运行

以下命令从仓库根目录执行，适用于 Windows x64、PowerShell、Python 3.13.5。需要 NVIDIA 驱动、CUDA Toolkit 12.9、Visual Studio 2022 Build Tools、FFmpeg 和 ffprobe。编译脚本默认使用 RTX 4060 Laptop 对应的 sm_89，其他环境请先检查架构与 MSVC 路径。

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
& $py -m pip install -r Room3D/reproduce/requirements-gpu.txt
& $py -m pip install --no-deps uniception==0.1.7
& .\Room3D_HD\code\build.cmd
& $py -I -B Room3D/reproduce/run.py download --out weights
```

原始数据、权重、训练检查点、预计算点云与实验快照单独保管。完整训练需要原始采集。将下方 F:/ 换成包含 20261205_104318_multi、20261205_104938_multi 和 20261205_105440_multi 三个目录的父目录。每次运行应指定新的空输出目录。

```powershell
& $py -I -B Room3D/reproduce/run.py from-raw --raw F:/ --model weights --showcase --out raw-run
& $py -I -B Room3D_HD/code/run.py train --cache raw-run/data --model weights --out hd-run
```

高斯模型与视频输出到 hd-run/generated。单独重渲染需要 raw-run/clouds/E_expanded.ply、hd-run/g4_mid.npz 和编译好的 splat.dll。

```powershell
$env:PYTHONPATH = "$PWD\Room3D\reproduce\src;$PWD\Room3D\reproduce\vendor"
$env:BASE = "$PWD\raw-run"
$env:PLUS = "$PWD\hd-run"
$env:PROD = "$PWD\outputs"
& $py -B Room3D_HD/code/movie_clean.py g4_mid
```

原工程的 hashes、verify 等离线复核模式另需完整实验快照与对应清单。观看仓库中的视频无需安装依赖。

## 上游组件

[MapAnything 代码](https://github.com/facebookresearch/map-anything) 使用随附的 [Apache 2.0 许可](Room3D/reproduce/vendor/LICENSE)。[模型权重](https://huggingface.co/facebook/map-anything) 按 CC BY-NC 4.0 使用。具体版本及校验值见 [模型清单](Room3D/reproduce/model/manifest.json)。
