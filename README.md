# Feedforward-Reconstruction

[会议室漫游视频](video/room-tour.mp4) · 1920 × 1080 · 30 fps · 40 秒 · 无字幕、无音轨

从 Insta360 X5 双镜头视频、IMU 和 Livox MID-360 扫描恢复室内场景。主实验把相同的 RGB 视图用于两组 MapAnything 前馈推理，A 仅用 RGB，B 额外使用支持视图上的稀疏深度。留出视图的深度只用于评测。扩展实验单列扫描轨迹辅助几何和逐场景 3D Gaussian Splatting 优化。

## 从哪里读代码

先看 [CLI](src/room_recon/cli.py)，再按调用顺序看 [前馈流程](src/room_recon/feedforward/pipeline.py) 和 [高清几何与高斯训练流程](src/room_recon/gaussian/pipeline.py)。旧文件名见 [完整迁移表](docs/migration.md)。

```text
├── pyproject.toml               包元数据、依赖与 room-recon 命令
├── setup.py                     映射独立的源码、配置与上游目录
├── requirements*.txt            CPU 与 GPU 环境的锁定版本
├── configs/mapanything/          模型配置、权重版本和 SHA-256
├── third_party/mapanything/      上游源码、许可与配色资源
├── docs/
│   ├── migration.md             旧文件名与模块迁移对照表
│   └── EXPERIMENTS.md           受控消融、水密网格、跨序列与闭环实验报告
├── notebooks/
│   └── colab_a100_m1_m2.ipynb   Google Colab A100 全流程与实验复现笔记本
├── src/room_recon/
│   ├── cli.py                   参数解析与输入校验
│   ├── runtime.py               各阶段的输入、输出与进程隔离
│   ├── sensor/                  解码、时钟同步、选帧、雷达里程计与跨段标定
│   ├── feedforward/             视图划分、A/B 推理、TSDF 融合与 E 扩展
│   ├── hd_geometry/             840 px 推理、位姿回灌、MLS、水密网格与 4K UV 烘焙
│   │   └── bake_uv_mesh.py      网格减面、UV 展开与 4K 纹理及 GLB 烘焙
│   ├── gaussian/                CUDA 线性辐射光栅化、HDR 建模、训练与梯度分裂
│   │   └── highres_views.py     1600 px 原生高分辨视角抽取
│   ├── evaluation/              留出评测、LPIPS、消融、标定稳定性与快照复核
│   │   └── evaluate_lpips.py    全量 RGB、LPIPS、清晰度与离轨多视角深度一致性评测
│   ├── experiments/             104938 跨序列泛化与 A/B 闭环 3DGS 初始化基准
│   └── visualization/           HDR 交互式 WebGL 查看器、相机轨迹与超采样漫游渲染
├── tests/                       包导入、命令帮助与外部数据回归
└── video/room-tour.mp4          唯一随库发布的成片
```

1. [采集解码](src/room_recon/sensor/decode_capture.py) → [时钟同步](src/room_recon/sensor/synchronize_clocks.py) → [雷达里程计](src/room_recon/sensor/lidar_odometry.py) → [外参拟合](src/room_recon/sensor/fit_extrinsics.py) → [跨段检验](src/room_recon/sensor/validate_extrinsics.py)。104318 用于拟合，104938 用于跨段检查与复测，105440 用于主场景。
2. [生成视图](src/room_recon/feedforward/split_views.py) → [MapAnything A/B](src/room_recon/feedforward/mapanything_inference.py) → [TSDF 融合](src/room_recon/feedforward/tsdf_fusion.py) → [对齐并导出](src/room_recon/feedforward/export_aligned_clouds.py)。启用 `--showcase` 后另做上下裁切、E 点云和 [留出时刻隔离](src/room_recon/feedforward/holdout_split.py)。
3. [840 px 分组推理](src/room_recon/hd_geometry/infer_840px_groups.py) → [深度融合](src/room_recon/hd_geometry/fuse_840px_depth.py) → [高斯初始化](src/room_recon/hd_geometry/colorize_gaussian_seeds.py)。第一轮高斯训练后用修正位姿重新着色，另导出去浮层对照。扫描表面经 [MLS 局部拟合](src/room_recon/hd_geometry/fit_mls_surface.py)，第三轮后结合高斯颜色和跨尺度支持生成米制点云与覆盖对照。
4. [高斯优化](src/room_recon/gaussian/optimize_gaussians.py) 使用 [PyTorch 投影](src/room_recon/gaussian/cuda_rasterizer.py) 和 [CUDA 光栅化](src/room_recon/gaussian/splat.cu)。前两轮后分别按梯度分裂，第四轮增加反向镜头和局部裁切。沿用开发集选定的 `g4_mid`，导出查看器和 [无字漫游](src/room_recon/visualization/render_tour.py)。

## 安装

以下命令在仓库根目录的 Windows PowerShell 中运行。本地验证使用 CPython 3.13.5、RTX 4060 Laptop、PyTorch 2.6.0+cu124、CUDA Toolkit 12.9 和 Visual Studio 2022 Build Tools 的 x64 MSVC。解码和渲染还需要 PATH 中的 ffprobe 与 FFmpeg，视频编码依赖 h264_nvenc。仅看视频无需安装。

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
$rr = ".\.venv\Scripts\room-recon.exe"
& $py -m pip install -e .
& $rr --help
```

以上可运行 CPU 快照核验。完整重建、全量导入和视频渲染还需下列 GPU 依赖。未使用的上游训练及 GUI 组件无需安装。

```powershell
& $py -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
& $py -m pip install -r requirements-gpu.txt
& $py -m pip install --no-deps uniception==0.1.7
& $rr build-cuda --arch sm_89
& $rr check-cuda
```

`build-cuda` 会编译并自检，`check-cuda` 可独立重跑前向与梯度检查。其他架构请调整 `--arch`。入口也可以写成 `python -m room_recon`。各命令接收路径参数，子进程由 CLI 配置，无需手工设置环境变量。

## 从采集或缓存重建

原始采集、完整缓存、模型权重、训练检查点和交付快照均需另备。此处用 `work/` 作为仓库内已忽略的输出目录。每次选新目录，避免覆盖历史结果。下列路径均可替换为绝对路径。

```powershell
& $rr download --out weights
```

若已有匹配 [模型清单](configs/mapanything/manifest.json) 的 `model.safetensors`，直接将其所在目录传给 `--model`。以下两条输入路线任选其一。

**原始采集**的父目录应包含 `20261205_104318_multi`、`20261205_104938_multi` 和 `20261205_105440_multi`。保留原始双轨 INSV 与雷达文件。

```powershell
$run = "work/raw-run"
& $rr from-raw --raw F:/ --model weights --showcase --out $run
```

**本地缓存**使用上次完整运行的 `data/`，三个序列目录中须包含已解码的传感器数据、`laser.bin`、帧表和原始双镜头 JPEG。复用解码结果后，重新计算同步、里程计、标定和模型预测。精简快照缺少这些输入。

```powershell
$run = "work/cache-run"
& $rr from-cache --cache D:/captures/decoded/data --model weights --showcase --out $run
```

只做 A/B 可省略 `--showcase`。后续高清几何与高斯训练需要该选项生成的 `data/holdout`、`data/survey`、额外视图、`clouds/E_expanded.ply` 和 `evidence/placement.json`。传给 `--run` 的是包含这三类子目录的运行根目录。

```powershell
& $rr train --run $run --model weights --out work/hd-run
```

Linux 与 Google Colab A100 同样支持完整训练与视频渲染。`room-recon build-cuda --arch auto` 会按当前显卡自动编译 `libsplat.so` 并检查前向和反向梯度，视频编码器在无 `h264_nvenc` 时自动回退到 `libx264`。

`room-recon train --mode` 支持 10 种训练模式，覆盖完整升级路径与单因素对照：

- `baseline`、`geolock`、`pro`、`hdr`、`sharp` 依次对应 M1 基线、M2 几何锁死、M3 多视角平面门控 2 阶球谐、M4 物理快门 HDR 与 M4.5 两轮分裂精修。
- `ablate_depth`、`ablate_sh2_gated`、`ablate_hdr_only` 用于严格单因素消融，独立隔离深度约束、平面门控 2 阶球谐与物理快门建模。
- `linear_hdr` 在 CUDA 光栅化核内直接执行正值线性辐射累积，叠加可微面元法向一致性与 SpotLess 残差加权，将留出深度 `<= 5 cm` 精度推升至 `89.53%`、中位误差降至 `1.28 cm`、物理 HDR LPIPS 降至 `0.16361`。
- `ultra` 结合 `highres_views.py` 抽取的原生 `1600 px` 视图与 AbsGS 梯度分裂进行高分辨训练，并支持通过 `--prep-from` 复用前序几何准备结果、通过 `--sync-dir` 按轮同步与断点续训。

离线交互式 WebGL 2 查看器 `01_高斯漫游.html` 已升级支持动态紧致包围盒、`-1.5 EV` 至 `+1.5 EV` 实时物理曝光滑块、在线 Reinhard 色调映射以及第三页签几何与网格画廊，自动嵌入水密 Clay、4K UV 烘焙对照、HDR 曝光序列与离轨深度图。

```bash
room-recon build-cuda --arch auto
room-recon train --run work/raw-run --model weights --mode geolock --out work/hd-geolock
room-recon train --run work/raw-run --model weights --mode pro --out work/hd-pro
room-recon train --run work/raw-run --model weights --mode hdr --prep-from work/hd-pro --out work/hd-hdr
room-recon train --run work/raw-run --model weights --mode linear_hdr --prep-from work/hd-pro --out work/hd-linear-hdr
room-recon train --run work/raw-run --model weights --mode ultra --prep-from work/hd-pro --sync-dir work/sync-ultra --out work/hd-ultra
room-recon evaluate-lpips --run work/raw-run --checkpoint work/hd-linear-hdr/g4_q3.npz --out work/lpips_eval.json
room-recon extract-mesh --run work/raw-run --checkpoint work/hd-linear-hdr/g4_q3.npz --ev 0.25 --out work/mesh
room-recon bake-uv-mesh --mesh work/mesh/Room_Mesh.ply --checkpoint work/hd-linear-hdr/g4_q3.npz --target-tris 120000 --tex-size 4096 --ev 0.25 --out work/uv4k
room-recon benchmark-104938 --run work/raw-run --out work/benchmark-104938
room-recon closed-loop-ab --run work/raw-run --prep-from work/hd-hdr --out work/closed-loop-ab
room-recon render-tour --checkpoint work/hd-linear-hdr/g4_q3.npz --cloud work/raw-run/clouds/E_expanded.ply --ss 2 --blur 0.20 --ev 0.25 --out work/room-tour-aa.mp4
room-recon compare-tours --left work/hd-run/g4_mid.npz --right work/hd-linear-hdr/g4_q3.npz --ss 2 --blur 0.20 --right-ev 0.25 --out work/cmp
room-recon compare-grid --checkpoints work/hd-run/g4_mid.npz work/hd-geolock/g4_mid.npz work/hd-pro/g4_q3.npz work/hd-hdr/g4_q3.npz work/hd-linear-hdr/g4_q3.npz --labels M1 M2 M3 M4 LinearHDR --ev-shift 0.25 --out work/grid
```

完整数据表、单因素消融结论、水密网格精度、序列 `104938` 泛化结果与闭环初始化曲线见 [完整实验与消融报告](docs/EXPERIMENTS.md)。Colab A100 一键实验笔记本位于 [colab_a100_m1_m2.ipynb](notebooks/colab_a100_m1_m2.ipynb)。

训练工作目录保留 `g4_mid.npz`，成品位于 `work/hd-run/generated/`，包括 `HD_metric.ply`、`HD_mls.ply`、`HD_consensus.ply`、`Room_GS.ply`、离线漫游页面与 `room-tour.mp4`。量测使用米制点云，三维高斯用于外观渲染。

## 单独重渲染

准备好训练检查点和开场点云后，执行一条命令即可。无需原始采集、MapAnything 权重或外部快照。输出应为新文件。

```powershell
& $rr render-tour --checkpoint work/hd-run/g4_mid.npz --cloud "$run/clouds/E_expanded.ply" --out work/rerender.mp4
```

## 使用外部快照离线复核

以下命令仅适用于另行保存的交付快照。每个需要存档的命令都要求显式指定 `--snapshot`。主快照含 `reproduce/data/`、`clouds/` 和 `evidence/`，扩展快照含 `results/` 和对应 PLY。两者可放在不同位置。只有 `hashes` 需要目录内的 `SHA256SUMS.txt`。核验输出写在快照之外。

```powershell
$main = "D:/archive/Room3D"
$hd = "D:/archive/Room3D_HD"
$cache = "D:/captures/decoded/data"
$checkpoint = "D:/training/g4_mid.npz"
& $rr hashes --snapshot $main
& $rr hashes --snapshot $hd
& $rr verify --snapshot $main --out work/check-main
& $rr verify-hd --snapshot $main --hd-snapshot $hd --out work/check-hd
& $rr replay --snapshot $main --hd-snapshot $hd
& $rr evaluate-checkpoint --snapshot $main --hd-snapshot $hd --cache $cache --checkpoint $checkpoint --out work/check-g4
```

- `verify` 在 CPU 上复算主实验、标定、消融、时刻稳定性和 E 的留出评估。`verify-hd` 复算 58 个机位的图像指标及三份几何结果。
- `replay` 从导出的高斯 PLY 重新渲染整图。`evaluate-checkpoint` 从训练检查点复评，额外检查包含 `pool`、`front`、`rear` 的完整缓存与 44 个留出时刻。共同有效区域 SSIM 与整图 SSIM 的掩膜不同。
- 其他快照命令包括 `validate-3d`、`texture`、`atlas`、`fit`、`stability`、`export`、`infer`、`extend`、`sensitivity` 和 `color-ablation`。使用 `& $rr <命令> --help` 查看额外参数。`atlas` 还需原快照中的 `figures/`。`color-ablation` 需要相同顶点顺序的 `joint10.ply`。颜色消融、深度干预和标定稳定性分析均在 `evaluation/`，不参与最终视频的渲染。

## 测试

```powershell
& $py -I -B -m unittest discover -s tests -v
& $py -I -B tests/run_regression.py --snapshot $main --hd-snapshot $hd --cache $cache --checkpoint $checkpoint --video video/room-tour.mp4 --out work/regression
```

第一条检查项目全量导入、所有子命令帮助、缺参处理、资源及开场投影。第二条要求本机 CUDA 工具链和前述外部输入，使用全新输出目录，重新编译并严格比较 58 张 RGB 数组、三份深度汇总和视频 SHA-256。跨驱动或编码器版本的 MP4 字节可能不同，应进一步核对解码帧。完整训练与固定检查点回归是两项独立工作。

## 上游代码与权重

[MapAnything](https://github.com/facebookresearch/map-anything) 的源码和 [Apache 2.0 许可](third_party/mapanything/LICENSE) 随库保留。[模型权重](https://huggingface.co/facebook/map-anything) 的使用遵循 CC BY-NC 4.0。
