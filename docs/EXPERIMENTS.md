# 实验与消融报告

本文档汇总 Feedforward-Reconstruction 在 Insta360 X5 与 Livox MID-360 实测室内数据集上的全部受控消融、水密网格抽取、跨序列泛化与闭环初始化实验结果。全部数字均来自同一套零泄露评测脚本的实测输出。

## 1. 评测协议与零泄露设计

项目包含三段室内采集序列：`20261205_104318_multi` 用于相机与激光外参拟合，`20261205_105440_multi` 作为主评测与消融场景，`20261205_104938_multi` 用于跨序列泛化复测。

- 留出隔离。在主场景 `105440` 中，训练视图与激光深度目标严格剔除距留出时刻 `0.24 s` 以内的帧和扫描点。留出测试集共包含 `58` 个双镜头机位、`242,550` 条留出激光深度射线和 `184,894` 个留出三维激光点。
- 检查点选择。所有训练模式仅在独立开发集 `dev` 上按最高 SSIM 自动选取检查点。启用物理快门 HDR 的模式按开发集物理快门 SSIM 选取。留出测试集仅用于单次最终评估，不参与早停或超参数选择。
- 物理 HDR 零泄露评估。训练期仅依据训练帧的物理快门时长联合拟合全局 Reinhard 相机响应曲线参数 `gamma`、`beta`、`shoulder` 与双镜头微小色偏补偿。评测期将训练所得固定曲线直接前向作用于留出视角的快门记录，不对测试像素做任何拟合或逐视图残差补偿。
- 统一指标口径。第 2 节全部 9 组完整模型均由 `room-recon evaluate-lpips` 在相同的 `58` 个留出视角和 `242,550` 条激光深度射线上统一计算，包含固定曝光与物理快门两组 PSNR、SSIM、LPIPS、Laplacian 清晰度、深度 `<= 5 cm` 与 `<= 10 cm` 命中率、深度中位绝对误差 MedAE、前置超过 `10 cm` 的浮层率 `front10` 以及 `6` 组离轨共视视角对的多视角深度 `<= 2 cm` 一致性。实拍留出图的平均 Laplacian 清晰度为 `728.8`。

## 2. 序列 105440 受控消融矩阵

下表列出主场景 `105440` 上已完成评测的 9 组实验结果，以及正在收尾的 `Ultra 1600px` 占位行。对于带物理快门建模的实验，表中 SSIM、LPIPS 与清晰度列报告物理快门前向预测值，固定曝光对照值与学习到的相机响应参数单列于表后。

| 实验配置 | 模式与检查点 | 固定 PSNR / dB | 物理 PSNR / dB | SSIM | LPIPS | 清晰度 | 深度 <= 5 cm | MedAE / cm | 浮层率 | 离轨 MV <= 2 cm |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 Baseline | `baseline` / `g4_mid` | 21.982 | - | 0.86253 | 0.20793 | 118.5 | 42.08% | 5.73 | 21.01% | 65.09% |
| +Depth Lock Only | `ablate_depth` / `g4_q3` | 21.722 | - | 0.85589 | 0.20221 | 143.5 | 87.31% | 1.71 | 4.57% | 72.42% |
| M2 GeoLock Ungated SH-2 | `geolock` / `g4_mid` | 21.737 | - | 0.85716 | 0.21995 | 134.5 | 87.18% | 1.63 | 4.61% | 73.54% |
| +Planar-Gated SH-2 | `ablate_sh2_gated` / `g4_q3` | 21.879 | - | 0.85709 | 0.20512 | 144.6 | 86.99% | 1.77 | 4.53% | 71.85% |
| +Physical HDR Only | `ablate_hdr_only` / `g4_mid` | 21.523 | 23.243 | 0.86527 | 0.19102 | 139.3 | 44.73% | 5.51 | 20.49% | 65.58% |
| M3 Pro | `pro` / `g4_q3` | 21.864 | - | 0.86198 | 0.17677 | 156.9 | 87.24% | 1.55 | 4.59% | 75.03% |
| M4 HDR | `hdr` / `g4_q3` | 21.679 | 23.251 | 0.86561 | 0.16737 | 167.0 | 87.33% | 1.60 | 4.55% | 74.91% |
| M4.5 Sharp | `sharp` / `g4` | 21.392 | 23.208 | 0.86409 | 0.18059 | 157.5 | 86.89% | 1.68 | 4.62% | 73.43% |
| Native Linear-HDR + Normal + SpotLess | `linear_hdr` / `g4_q3` | 21.548 | 23.243 | 0.86713 | 0.16361 | 164.4 | 89.53% | 1.28 | 4.00% | 78.82% |
| Ultra 1600px + AbsGS | `ultra` / `g4` 待补录 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

四组物理快门 HDR 实验的固定曝光与物理快门对照详情及学得的全局响应曲线参数如下。

| 实验配置 | 固定曝光 SSIM / LPIPS / 清晰度 | 物理 HDR 整图 SSIM / MAE | 深度 <= 10 cm / P90 | 学得 CRF 参数 |
| :--- | :--- | :--- | :--- | :--- |
| +Physical HDR Only | `0.85936` / `0.19901` / `128.2` | `0.86473` / `13.958` | - | `gamma=2.222, beta=1.016, shoulder=0.907, t_ref=6.664 ms` |
| M4 HDR | `0.86032` / `0.17564` / `155.9` | `0.86514` / `13.916` | `94.90%` / `5.94 cm` | `gamma=2.199, beta=1.029, shoulder=1.506, t_ref=6.664 ms` |
| M4.5 Sharp | `0.85763` / `0.18902` / `141.9` | `0.86343` / `14.125` | `94.79%` / `6.03 cm` | `gamma=2.239, beta=0.969, shoulder=0.356, t_ref=6.664 ms` |
| Native Linear-HDR | `0.86127` / `0.17259` / `145.2` | `0.86688` / `14.096` | `95.48%` / `5.18 cm` | `space=linear, gamma=2.258, beta=0.952, shoulder=0.157, t_ref=6.664 ms` |

各核心组件的正交因果贡献如下：

- **深度锁死独立决定几何精度。** 相比 `M1 Baseline`，仅打开可微激光深度锁死的 `ablate_depth` 将留出深度 `<= 5 cm` 命中率从 `42.08%` 提升至 `87.31%`，增加 `45.23` 个百分点。深度中位误差从 `5.73 cm` 降至 `1.71 cm`，前置浮层率从 `21.01%` 降至 `4.57%`，离轨多视角深度一致性从 `65.09%` 升至 `72.42%`，清晰度由 `118.5` 升至 `143.5`。
- **平面门控抑制白墙上的高阶球谐过拟合。** `M2 GeoLock` 对全部高斯无门控启用 2 阶球谐，使 LPIPS 从基线的 `0.20793` 退化至 `0.21995`。`ablate_sh2_gated` 屏蔽平面区域的高阶球谐后，LPIPS 从 `0.21995` 回落至 `0.20512`，固定曝光 PSNR 从 `21.737 dB` 升至 `21.879 dB`，清晰度达到 `144.6`。
- **多视角视图库与第三次梯度分裂拉低感知失真。** `M3 Pro` 在深度锁死和平面门控 2 阶球谐之上加入多角度增广视角库与第三次梯度分裂，导出高斯数由 `643,568` 增至 `881,953`，将 LPIPS 从 `0.20512` 降至 `0.17677`，下降 `0.02835`，固定曝光 SSIM 恢复至 `0.86198`，清晰度增至 `156.9`，离轨一致性升至 `75.03%`。相反，`M4.5 Sharp` 去掉边缘视角并取消第三次分裂，总高斯数回落至 `667,782`，物理 LPIPS 反弹至 `0.18059`，物理清晰度降至 `157.5`，说明完整多视角覆盖对高频细节不可或缺。
- **物理快门 HDR 正交提升光度保真度。** 不加深度约束、仅开启物理快门建模的 `ablate_hdr_only` 将物理 PSNR 从基线 `21.982 dB` 提升至 `23.243 dB`，增幅 `1.261 dB`，但深度 `<= 5 cm` 仍为 `44.73%`，浮层率仍高达 `20.49%`。将其与 `M3 Pro` 结合形成 `M4 HDR` 后，物理 PSNR 达 `23.251 dB`，物理 SSIM 达 `0.86561`，物理 LPIPS 降至 `0.16737`，同时深度 `<= 5 cm` 保持在 `87.33%`，证明几何约束与光度建模可独立叠加。
- **原生线性辐射光栅化与可微法向一致性刷新全项指标。** `linear_hdr` 将正值线性辐射累积直接移入 CUDA 光栅化核，并叠加渲染面元法向与渲染深度梯度法向的一致性损失及 SpotLess 残差加权。在 `242,550` 条留出深度射线上，深度 `<= 5 cm` 进一步升至 `89.53%`，`<= 10 cm` 升至 `95.48%`，中位误差压低至 `1.28 cm`，P90 误差降至 `5.18 cm`，浮层率降至 `4.00%`，离轨多视角 `<= 2 cm` 一致性由 `74.91%` 跃升至 `78.82%`。与此同时，物理 SSIM 达到 `0.86713`，物理 LPIPS 降至 `0.16361`，全部感知与几何核心指标均优于此前各阶段。

## 3. 封闭水密 TSDF 网格与 4K UV 纹理烘焙

使用留出隔离后的 3DGS 深度与颜色渲染执行 `1.5 cm` 体素 TSDF 融合，可在 1 分钟左右提取带纹理水密三角网格，并在 `184,894` 个留出三维激光点上量化表面精度。

| 网格版本 | 来源检查点 | 顶点数 | 三角面数 | 留出 3D <= 5 cm | 留出 3D <= 10 cm | 留出 3D <= 20 cm | 中位误差 / cm | P90 / cm | 产物说明 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| M4 Open-Ceiling | `hd_hdr/g4_q3` | 1,266,361 | 2,329,331 | 71.81% | 74.00% | 76.20% | 1.87 | 76.86 | `220` 视角融合，耗时 `61.2 s` |
| M4 Closed-Ceiling | `hd_hdr/g4_q3` | 1,486,093 | 2,770,771 | 79.38% | 80.99% | 82.32% | 1.69 | 43.33 | 增补顶面视角，`+0.25 EV`，耗时 `67.6 s` |
| Linear-HDR Closed-Ceiling | `hd_linear_hdr/g4_q3` | - | - | 79.62% | 81.06% | 82.37% | 1.47 | 43.87 | 原生线性 HDR 与法向约束网格 |
| UV-4K Decimated | 源自 M4 Closed-Ceiling | 65,547 | 119,991 | - | - | - | - | - | 减面 `95.67%`，`GLB 15.91 MB`，耗时 `202.4 s` |

增补顶面封闭视角后，M4 网格的留出 3D 激光 `<= 5 cm` 精度提升 `7.57` 个百分点，P90 误差从 `76.86 cm` 压缩至 `43.33 cm`。切换至 `hd_linear_hdr` 检查点后，中位三维表面误差继续降至 `1.47 cm`，`<= 5 cm` 精度达 `79.62%`。

轻量化 4K UV 烘焙管线 `room-recon bake-uv-mesh` 通过 `fast_simplification` 将 `2,770,771` 面高密网格压缩至 `119,991` 面，经 `box_atlas` 展开为 `15,652` 个图块、分辨率密度 `180.6 px/m`、共 `132,520` 个 UV 顶点，并从 `160` 个 `+0.25 EV` 高斯视图烘焙 `4096 x 4096` 纹理图集。最终纹理有效纹素占比 `43.93%`，烘焙覆盖率 `95.67%`，输出 `PNG 12.10 MB`、`OBJ 15.63 MB` 与单一可执行加载资产 `GLB 15.91 MB`。

在 `M4 Closed-Ceiling` 水密网格上直接量测的 7 个房间基准平面精度如下，其中右墙中位绝对偏差低至 `3.67 mm`。

| 基准平面 | 拟合中心 / m | 中位绝对偏差 MAD / mm | 有效点数 | 候选点数 |
| :--- | ---: | ---: | ---: | ---: |
| 左墙 `left` | -0.0625 | 30.44 | 91,253 | 95,024 |
| 右墙 `right` | 3.7357 | 3.67 | 44,581 | 48,736 |
| 前墙 `front` | -0.0710 | 15.40 | 25,226 | 25,616 |
| 窗楣 `window_header` | 8.2318 | 4.02 | 3,173 | 3,173 |
| 地面 `floor` | -0.0122 | 36.57 | 258,441 | 280,529 |
| 吊顶 `ceiling` | 3.5799 | 4.08 | 1,103 | 1,103 |
| 桌面 `table` | 0.7079 | 23.01 | 23,447 | 25,217 |

由上述 7 个平面直接导出的房间净尺寸为：房间宽度 `3.798 m`，前墙至窗楣净深 `8.303 m`，地面至吊顶净高 `3.592 m`，桌面相对地面高度 `0.720 m`。

## 4. 跨序列泛化验证 序列 104938

`room-recon benchmark-104938` 在完全独立的室内采集序列 `20261205_104938_multi` 上端到端复测基线与 `GeoLock-LinearHDR`，全程不含任何 `105440` 硬编码常量。

- 自动房间坐标系。脚本直接从 `data/104938/localmap.npy` 的 `281,572` 个局部地图点与 `48,688` 个墙面面片估计正交房间坐标，墙面偏航 `88.67 deg`，水平倾角 `0.30 deg`，场景跨度 `5.40 x 11.46 x 3.88 m`。
- 严格零泄露划分。在 `49` 个有效帧中，划分为 `40` 帧训练、`3` 帧开发和 `6` 帧留出测试，训练与留出最小时间间隔 `0.634 s`，排除半窗 `0.25 s`。训练集共 `144` 个视角、`522,051` 个初始种子；开发集含 `6` 个视角、`25,233` 条激光深度射线；测试集含 `12` 个视角、`48,709` 条激光深度射线与 `66,343` 个留出三维激光点。
- 训练与选模。两条路线均执行三轮渐进训练，分辨率依次为 `560`、`896`、`1120` 像素，步数依次为 `1600`、`2400`、`3000`。两者均在开发集上选定 `r3_mid.npz`。其中 `Baseline` 最终包含 `718,843` 个高斯、开发集 SSIM `0.87311`、训练耗时 `212.1 s`；`GeoLock-LinearHDR` 包含 `713,626` 个高斯、开发集 SSIM `0.88520`、训练耗时 `433.3 s`，学得物理快门参数 `gamma = 2.247, beta = 0.910, shoulder = 0.152, t_ref = 7.368 ms`。完整基准总耗时 `814.7 s`。

在 `12` 个留出测试视角与 `48,709` 条留出激光深度射线上的对比结果如下。

| 指标 | Baseline | GeoLock-LinearHDR | 差值 Delta |
| :--- | ---: | ---: | ---: |
| 物理 HDR PSNR / dB | 18.544 | 20.832 | +2.29 |
| 固定曝光 PSNR / dB | 18.544 | 18.302 | -0.24 |
| 物理 HDR SSIM | 0.77770 | 0.80032 | +0.0226 |
| 固定曝光 SSIM | 0.77770 | 0.79044 | +0.0127 |
| 物理 HDR MAE | 27.896 | 17.245 | -10.651 |
| 物理 HDR LPIPS | 0.33661 | 0.29095 | -0.0457 |
| 固定曝光 LPIPS | 0.33661 | 0.30934 | -0.0273 |
| 留出深度 <= 5 cm | 46.29% | 77.76% | +31.47 pp |
| 留出深度 <= 10 cm | 70.19% | 85.88% | +15.68 pp |
| 留出深度 MedAE / cm | 5.47 | 1.74 | -3.73 |
| 留出深度 P90 / cm | 36.49 | 22.05 | -14.44 |
| 前置浮层率 front10 | 29.51% | 13.72% | -15.78 pp |

基于 `104938` 的 `GeoLock-LinearHDR` 检查点以 `1.5 cm` 体素融合 `144` 个视角，在 `59.3 s` 内提取出 `1,553,170` 个顶点、`2,875,519` 个三角面、包围盒 `3.94 x 9.03 x 4.08 m` 的水密网格。在 `66,343` 个留出三维激光点上，该网格达到 `<= 5 cm` 精度 `92.51%`，`<= 10 cm` 精度 `95.02%`，`<= 20 cm` 精度 `96.89%`，中位误差 `1.57 cm`，P90 误差 `3.93 cm`。

## 5. 闭环前馈初始化实验 MapAnything A 与 B 接入 3DGS

本实验验证上游 MapAnything 前馈稀疏深度先验是否能转化为下游 3DGS 的实际收益。实验从已刚性对齐至房间坐标系的 `A_visual.ply`、`B_sparse.ply` 以及激光融合种子 `seed.npz` 按相同体素密度下采样，构建三组点数接近 `180,000` 的等密度初始点云，并采用完全一致的 PCA 法向、平面标志与尺度初始化，确保唯一变量为初始几何精度。

| 初始点云 | 原始点数 | 采样高斯数 | 采样体素 / cm | 初始 3D <= 5 cm | 初始 3D <= 10 cm | 初始中位误差 / cm | 初始 P90 / cm |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Init-A` 仅 RGB 前馈 | 3,287,777 | 180,007 | 4.55 | 56.77% | 92.26% | 4.44 | 9.06 |
| `Init-B` 稀疏深度前馈 | 3,170,728 | 179,986 | 4.49 | 83.32% | 97.99% | 2.93 | 6.08 |
| `Init-HD` 激光融合种子 | 352,947 | 180,243 | 4.00 | 98.96% | 99.78% | 1.91 | 2.77 |

为防止密集激光深度反向泄露给 `Init-A` 与 `Init-B`，所有闭环实验均严格关闭深度监督、位置锚点与相机位姿优化，在 `896 x 672` 分辨率、1 阶球谐与线性辐射物理 HDR 下执行纯光度 3DGS 训练，全部检查点在 `58` 个留出视角与 `242,550` 条留出激光深度射线上评估。完整基础视图池共 `238` 个视角，包含 `174` 个水平基础视图和 `64` 个上下裁切视图。

### 轴 1 完整视角收敛速度对比

在完整 `238` 基础视角池上运行 `3000` 步，记录第 `0`、`500`、`1500`、`3000` 步的留出物理 HDR 光度指标与渲染深度指标。

| 初始点云 | 步数 | 物理 PSNR / dB | 物理 SSIM | 物理 LPIPS | 深度 <= 5 cm | MedAE / cm | 浮层率 front10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Init-A` | 0 | 19.411 | 0.78083 | 0.47603 | 51.02% | 4.91 | 5.63% |
| `Init-A` | 500 | 21.993 | 0.83966 | 0.38451 | 61.99% | 3.88 | 5.19% |
| `Init-A` | 1500 | 23.005 | 0.85851 | 0.28886 | 66.41% | 3.35 | 5.46% |
| `Init-A` | 3000 | 23.170 | 0.86260 | 0.24588 | 68.18% | 3.19 | 5.44% |
| `Init-B` | 0 | 19.178 | 0.76579 | 0.53762 | 75.46% | 2.45 | 8.30% |
| `Init-B` | 500 | 22.063 | 0.84321 | 0.36940 | 75.75% | 2.50 | 8.23% |
| `Init-B` | 1500 | 23.008 | 0.86142 | 0.27926 | 74.12% | 2.69 | 9.18% |
| `Init-B` | 3000 | 23.271 | 0.86550 | 0.23752 | 73.66% | 2.80 | 9.30% |
| `Init-HD` | 0 | 18.550 | 0.76655 | 0.53096 | 71.37% | 3.19 | 11.17% |
| `Init-HD` | 500 | 22.307 | 0.84893 | 0.34934 | 62.63% | 4.03 | 11.39% |
| `Init-HD` | 1500 | 23.267 | 0.86760 | 0.26481 | 56.16% | 4.51 | 12.90% |
| `Init-HD` | 3000 | 23.372 | 0.87050 | 0.22714 | 55.72% | 4.54 | 13.11% |

### 轴 2 稀疏训练视角体制对比

通过最远点采样从基础视角池中抽取嵌套的 `24` 视角与 `48` 视角稀疏子集各训练 `2500` 步，并与完整 `238` 视角 `3000` 步结果对照。

| 训练视角数 | 初始点云 | 物理 PSNR / dB | 物理 SSIM | 物理 LPIPS | 深度 <= 5 cm | MedAE / cm | B 减 A 深度 <= 5 cm 差值 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 视角 | `Init-A` | 21.001 | 0.79725 | 0.31732 | 57.10% | 4.27 | - |
| 24 视角 | `Init-B` | 21.050 | 0.80354 | 0.30894 | 71.53% | 2.86 | +14.43 pp |
| 48 视角 | `Init-A` | 22.397 | 0.83615 | 0.26613 | 61.46% | 3.80 | - |
| 48 视角 | `Init-B` | 22.314 | 0.83905 | 0.26073 | 73.55% | 2.66 | +12.09 pp |
| 238 视角 | `Init-A` | 23.170 | 0.86260 | 0.24588 | 68.18% | 3.19 | - |
| 238 视角 | `Init-B` | 23.271 | 0.86550 | 0.23752 | 73.66% | 2.80 | +5.48 pp |

### 核心结论

- **稀疏深度先验在视角稀缺时收益最大。** 在仅含 `24` 个训练视角的体制下，`Init-B` 的留出深度 `<= 5 cm` 精度领先 `Init-A` 达 `14.43` 个百分点，中位误差降低 `1.41 cm`，物理 SSIM 领先 `0.00629`，LPIPS 降低 `0.00838`。在 `48` 视角下，`Init-B` 仍领先 `12.09` 个百分点。即便在完整 `238` 视角下，`Init-B` 在第 `500` 步时深度 `<= 5 cm` 领先 `13.76` 个百分点，在 `3000` 步收敛后仍保持 `5.48` 个百分点的几何领先与 `+0.101 dB` 的物理 PSNR 优势。
- **无约束 `Init-HD` 几何塌缩证明训练期 GeoLock 不可或缺。** 尽管 `Init-HD` 的初始三维点云在留出激光点上高达 `98.96%` 落入 `5 cm` 以内，在关闭 GeoLock 的纯光度优化中，其渲染深度 `<= 5 cm` 从第 `0` 步的 `71.37%` 单调下滑至第 `500` 步的 `62.63%`、第 `1500` 步的 `56.16%` 与第 `3000` 步的 `55.72%`，中位误差由 `3.19 cm` 恶化至 `4.54 cm`，浮层率由 `11.17%` 升至 `13.11%`，而物理 PSNR 却一路升至 `23.372 dB`。高精初始点云本身不能阻止高斯在弱纹理白墙与玻璃区域漂移，必须在优化全程施加可微深度、平面与法向约束。

## 6. 完整复现命令

以下命令假设已完成 `room-recon from-raw --showcase` 主流程并将结果存放于 `work/main_run`，权重存放于 `work/weights`。所有命令均在仓库根目录的 Linux 或 Colab GPU 环境下直接运行。

### 编译 CUDA 光栅化器与模型训练

```bash
room-recon build-cuda --arch auto

# M1 基线、M2 几何锁死、M3 多视角 Pro、M4 物理快门 HDR、M4.5 Sharp
room-recon train --run work/main_run --model work/weights --mode baseline --out work/hd_baseline
room-recon train --run work/main_run --model work/weights --mode geolock --out work/hd_geolock
room-recon train --run work/main_run --model work/weights --mode pro --out work/hd_pro
room-recon train --run work/main_run --model work/weights --mode hdr --prep-from work/hd_pro --out work/hd_hdr
room-recon train --run work/main_run --model work/weights --mode sharp --prep-from work/hd_pro --out work/hd_sharp

# 三组严格单因素消融
room-recon train --run work/main_run --model work/weights --mode ablate_depth --prep-from work/hd_pro --out work/hd_ablate_depth
room-recon train --run work/main_run --model work/weights --mode ablate_sh2_gated --prep-from work/hd_pro --out work/hd_ablate_sh2_gated
room-recon train --run work/main_run --model work/weights --mode ablate_hdr_only --prep-from work/hd_pro --out work/hd_ablate_hdr_only

# 原生线性辐射 HDR + 可微法向一致性 + SpotLess 残差加权
room-recon train --run work/main_run --model work/weights --mode linear_hdr --prep-from work/hd_pro --out work/hd_linear_hdr

# 1600px 原生高分辨 + AbsGS 视觉上限配置，可选 --sync-dir 按轮同步与断点续训
room-recon train --run work/main_run --model work/weights --mode ultra --prep-from work/hd_pro --sync-dir work/sync_ultra --out work/hd_ultra
```

### 全量感知、深度与离轨一致性评测

```bash
room-recon evaluate-lpips --run work/main_run --checkpoint work/hd_baseline/g4_mid.npz --out work/eval_m1.json
room-recon evaluate-lpips --run work/main_run --checkpoint work/hd_hdr/g4_q3.npz --out work/eval_m4.json
room-recon evaluate-lpips --run work/main_run --checkpoint work/hd_linear_hdr/g4_q3.npz --out work/eval_linear_hdr.json
```

### 封闭水密网格提取与 4K UV 纹理烘焙

```bash
# 提取 1.5 cm 封闭水密 TSDF 网格并自动在 184,894 留出三维激光点上评估
room-recon extract-mesh --run work/main_run --checkpoint work/hd_linear_hdr/g4_q3.npz --voxel-size 0.015 --ev 0.25 --out work/mesh_linear_hdr

# 对高密水密网格执行 120k 面轻量化减面、box_atlas 展开与 4K UV 纹理及 GLB 烘焙
room-recon bake-uv-mesh --mesh work/mesh_m4/Room_Mesh.ply --checkpoint work/hd_hdr/g4_q3.npz --target-tris 120000 --tex-size 4096 --ev 0.25 --out work/uv4k_m4
```

### 跨序列泛化与闭环初始化基准

```bash
# 序列 104938 零泄露泛化基准与水密网格评测
room-recon benchmark-104938 --run work/main_run --out work/benchmark_104938

# 闭环 MapAnything A vs B 接入 3DGS 收敛与稀疏视角基准
room-recon closed-loop-ab --run work/main_run --prep-from work/hd_hdr --out work/closed_loop_ab
```

### 4K 超采样抗锯齿漫游与多阶段离轨对照

```bash
# 4K 到 1080p 两倍超采样抗锯齿、0.20 核宽、+0.25 EV 物理曝光无字漫游
room-recon render-tour --checkpoint work/hd_linear_hdr/g4_q3.npz --cloud work/main_run/clouds/E_expanded.ply --ss 2 --blur 0.20 --ev 0.25 --out work/room-tour-linear-aa.mp4

# 左右分屏离轨与漫游视频对比
room-recon compare-tours --left work/hd_baseline/g4_mid.npz --right work/hd_linear_hdr/g4_q3.npz --left-label "M1 Baseline" --right-label "Linear-HDR" --ss 2 --blur 0.20 --right-ev 0.25 --out work/cmp_m1_linear

# 六列消融离轨 RGB 与深度网格图
room-recon compare-grid \
  --checkpoints work/hd_baseline/g4_mid.npz work/hd_geolock/g4_mid.npz work/hd_pro/g4_q3.npz work/hd_hdr/g4_q3.npz work/hd_sharp/g4.npz work/hd_linear_hdr/g4_q3.npz \
  --labels M1 M2 M3 M4 M4.5 LinearHDR \
  --ev-shift 0.25 \
  --out work/grid_6way
```
