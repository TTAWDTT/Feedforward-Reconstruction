# 旧交付结构与新包对照

对照起点为 `c33960e`。旧文件名不作为导入别名保留。CLI 和库代码共用同一套包导入。所有新模块链接均指向仓库内的实际文件。

## 入口、资源与目录

| 旧路径 | 新路径或处理 |
|---|---|
| `Room3D/reproduce/run.py` | [统一命令](../src/room_recon/cli.py)、[前馈流程](../src/room_recon/feedforward/pipeline.py)、[缓存复用](../src/room_recon/sensor/reuse_decoded_cache.py)、[快照任务](../src/room_recon/evaluation/snapshot.py) |
| `Room3D_HD/code/run.py` | [统一命令](../src/room_recon/cli.py)、[训练流程](../src/room_recon/gaussian/pipeline.py)、[HD 快照核验](../src/room_recon/evaluation/verify_hd.py) |
| `Room3D/reproduce/vendor/` | [third_party/mapanything/](../third_party/mapanything/) 保留上游文件、原许可和配色资源 |
| `Room3D/reproduce/model/` | [configs/mapanything/](../configs/mapanything/) 保留两份 JSON |
| `Room3D/reproduce/requirements*.txt` | 根目录 [CPU](../requirements.txt) 和 [GPU](../requirements-gpu.txt) 依赖 |
| `Room3D_HD/code/build.cmd` | [gaussian/build_cuda.cmd](../src/room_recon/gaussian/build_cuda.cmd)，自动定位 MSVC，可选架构 |
| `Room3D_HD/code/splat.cu` | [gaussian/splat.cu](../src/room_recon/gaussian/splat.cu) |
| `Room3D/reproduce/src/atlas.html` | [visualization/atlas.html](../src/room_recon/visualization/atlas.html) |
| `Room3D_HD/code/viewer.html` | [visualization/viewer.html](../src/room_recon/visualization/viewer.html) |
| `video/room-tour.mp4` | [原路径与内容保持不变](../video/room-tour.mp4) |

## CLI 对照

| 旧用法 | 新命令与输入 |
|---|---|
| 主入口 download、from-raw、from-cache | `room-recon` 下同名子命令和原有输入参数 |
| 主入口 hashes 与 HD 入口 hashes | `room-recon hashes --snapshot <某份快照>` |
| 主入口 verify、validate-3d、texture、fit、stability、export、infer、extend、sensitivity | 同名子命令加 `--snapshot <主快照>` 与 `--out <空目录>`。需要权重的命令另传 `--model` |
| HD 入口 verify、replay | `verify-hd`、`replay`，分别传 `--snapshot` 和 `--hd-snapshot`，前者另传 `--out` |
| HD 入口 train | `train --run <主运行根目录> --model <权重目录> --out <空目录>` |
| 手工运行 raster.py、build.cmd | `check-cuda`、`build-cuda` |
| 手工运行 audit.py | `evaluate-checkpoint`，显式传入两份快照、完整缓存、检查点和输出目录 |
| 手工运行 movie_clean.py | `render-tour --checkpoint <检查点> --cloud <E 点云> --out <新 MP4>` |
| 手工运行 web.py、colour_trial.py | `atlas`、`color-ablation`，均显式传入快照 |

## 模块迁移

下表旧路径中的 `主/` 表示 `Room3D/reproduce/src/`，`扩/` 表示 `Room3D_HD/code/`。新路径均相对于 `src/room_recon/`。

### sensor

| 旧模块 | 新模块 |
|---|---|
| `主/capture.py` | [sensor/decode_capture.py](../src/room_recon/sensor/decode_capture.py) |
| `主/sync.py` | [sensor/synchronize_clocks.py](../src/room_recon/sensor/synchronize_clocks.py) |
| `主/frames.py` | [sensor/select_keyframes.py](../src/room_recon/sensor/select_keyframes.py) |
| `主/geometry.py` | [sensor/camera_geometry.py](../src/room_recon/sensor/camera_geometry.py) |
| `主/odometry.py` | [sensor/lidar_odometry.py](../src/room_recon/sensor/lidar_odometry.py) |
| `主/calibrate.py` | [sensor/fit_extrinsics.py](../src/room_recon/sensor/fit_extrinsics.py) |
| `主/cal_check.py` | [sensor/validate_extrinsics.py](../src/room_recon/sensor/validate_extrinsics.py) |
| `主/reference.py` | [sensor/build_scan_reference.py](../src/room_recon/sensor/build_scan_reference.py) |
| `主/poses.py` | [sensor/register_camera_poses.py](../src/room_recon/sensor/register_camera_poses.py) |

### feedforward

| 旧模块 | 新模块 |
|---|---|
| `主/views.py` | [feedforward/split_views.py](../src/room_recon/feedforward/split_views.py) |
| `主/pitch.py` | [feedforward/add_lower_views.py](../src/room_recon/feedforward/add_lower_views.py) |
| `主/replica.py` | [feedforward/repeat_sequence_views.py](../src/room_recon/feedforward/repeat_sequence_views.py) |
| `主/forward.py` | [feedforward/mapanything_inference.py](../src/room_recon/feedforward/mapanything_inference.py) |
| `主/volume.py` | [feedforward/tsdf_fusion.py](../src/room_recon/feedforward/tsdf_fusion.py) |
| `主/deliver.py` | [feedforward/export_aligned_clouds.py](../src/room_recon/feedforward/export_aligned_clouds.py) |
| `主/extra_views.py` | [feedforward/sample_off_axis_views.py](../src/room_recon/feedforward/sample_off_axis_views.py) |
| `主/auxiliary.py` | [feedforward/reconstruct_scan_guided.py](../src/room_recon/feedforward/reconstruct_scan_guided.py) |
| `主/extra_fusion.py` | [feedforward/fuse_off_axis_views.py](../src/room_recon/feedforward/fuse_off_axis_views.py) |
| `主/paint.py` | [feedforward/colorize_scan.py](../src/room_recon/feedforward/colorize_scan.py) |
| `主/showcase.py` | [feedforward/augment_scan_coverage.py](../src/room_recon/feedforward/augment_scan_coverage.py) |
| `主/expand.py` | [feedforward/generate_vertical_crops.py](../src/room_recon/feedforward/generate_vertical_crops.py) |
| `主/edge_mask.py` | [feedforward/lens_edge_mask.py](../src/room_recon/feedforward/lens_edge_mask.py) |
| `主/joint.py` | [feedforward/fuse_vertical_views.py](../src/room_recon/feedforward/fuse_vertical_views.py) |
| `主/finish_cloud.py` | [feedforward/filter_expanded_cloud.py](../src/room_recon/feedforward/filter_expanded_cloud.py) |
| `主/extension.py` | [feedforward/expanded_scene.py](../src/room_recon/feedforward/expanded_scene.py) |

### hd_geometry

| 旧模块 | 新模块 |
|---|---|
| `扩/prep.py` | [hd_geometry/prepare_scan_support.py](../src/room_recon/hd_geometry/prepare_scan_support.py) |
| `扩/hi.py` | [hd_geometry/infer_840px_groups.py](../src/room_recon/hd_geometry/infer_840px_groups.py) |
| `扩/geometry_hd.py` | [hd_geometry/fuse_840px_depth.py](../src/room_recon/hd_geometry/fuse_840px_depth.py) |
| `扩/paint_hd.py` | [hd_geometry/colorize_gaussian_seeds.py](../src/room_recon/hd_geometry/colorize_gaussian_seeds.py) |
| `扩/hybrid.py` | [hd_geometry/recolor_with_refined_poses.py](../src/room_recon/hd_geometry/recolor_with_refined_poses.py) |
| `扩/clean.py` | [hd_geometry/reject_floating_layers.py](../src/room_recon/hd_geometry/reject_floating_layers.py) |
| `扩/smooth.py` | [hd_geometry/fit_mls_surface.py](../src/room_recon/hd_geometry/fit_mls_surface.py) |
| `扩/finish.py` | [hd_geometry/transfer_gaussian_colors.py](../src/room_recon/hd_geometry/transfer_gaussian_colors.py) |
| `扩/select_hd.py` | [hd_geometry/select_metric_detail.py](../src/room_recon/hd_geometry/select_metric_detail.py) |
| `扩/fusion.py` | [hd_geometry/multiscale_consensus.py](../src/room_recon/hd_geometry/multiscale_consensus.py) |

### gaussian

| 旧模块 | 新模块 |
|---|---|
| `扩/raster.py` | [gaussian/cuda_rasterizer.py](../src/room_recon/gaussian/cuda_rasterizer.py) |
| `扩/train.py` | [gaussian/optimize_gaussians.py](../src/room_recon/gaussian/optimize_gaussians.py) |
| `扩/refine.py` | [gaussian/split_by_gradient.py](../src/room_recon/gaussian/split_by_gradient.py) |
| `扩/extra.py` | [gaussian/augment_training_views.py](../src/room_recon/gaussian/augment_training_views.py) |

### evaluation

| 旧模块 | 新模块 |
|---|---|
| `主/bench.py` | [evaluation/compare_rgb_sparse.py](../src/room_recon/evaluation/compare_rgb_sparse.py) |
| `主/audit_snapshot.py` | [evaluation/verify_feedforward.py](../src/room_recon/evaluation/verify_feedforward.py) |
| `主/evaluate.py` | [evaluation/depth_metrics.py](../src/room_recon/evaluation/depth_metrics.py) |
| `主/range_bins.py` | [evaluation/depth_by_range.py](../src/room_recon/evaluation/depth_by_range.py) |
| `主/photos3d.py` | [evaluation/heldout_photos.py](../src/room_recon/evaluation/heldout_photos.py) |
| `主/coverage3d.py` | [evaluation/heldout_coverage.py](../src/room_recon/evaluation/heldout_coverage.py) |
| `主/raytest.py` | [evaluation/visible_depth.py](../src/room_recon/evaluation/visible_depth.py) |
| `主/repeat_check.py` | [evaluation/pose_sensitivity.py](../src/room_recon/evaluation/pose_sensitivity.py) |
| `主/stability.py` | [evaluation/calibration_stability.py](../src/room_recon/evaluation/calibration_stability.py) |
| `主/intervention.py` | [evaluation/depth_intervention.py](../src/room_recon/evaluation/depth_intervention.py) |
| `主/scale.py` | [evaluation/measure_dimensions.py](../src/room_recon/evaluation/measure_dimensions.py) |
| `主/projective.py` | [evaluation/project_textures.py](../src/room_recon/evaluation/project_textures.py) |
| `主/colour_trial.py` | [evaluation/color_ablation.py](../src/room_recon/evaluation/color_ablation.py) |
| `扩/score_geo.py` | [evaluation/evaluate_hd_geometry.py](../src/room_recon/evaluation/evaluate_hd_geometry.py) |
| `扩/audit.py` | [evaluation/evaluate_checkpoint.py](../src/room_recon/evaluation/evaluate_checkpoint.py) |
| `扩/replay.py` | [evaluation/replay_gaussian_ply.py](../src/room_recon/evaluation/replay_gaussian_ply.py) |

### visualization

| 旧模块 | 新模块 |
|---|---|
| `主/render.py` | [visualization/point_cloud_renderer.py](../src/room_recon/visualization/point_cloud_renderer.py) |
| `主/web.py` | [visualization/build_point_cloud_atlas.py](../src/room_recon/visualization/build_point_cloud_atlas.py) |
| `扩/tour.py` | [visualization/camera_paths.py](../src/room_recon/visualization/camera_paths.py) |
| `扩/export.py` | [visualization/export_gaussian_viewer.py](../src/room_recon/visualization/export_gaussian_viewer.py) |
| `扩/movie_clean.py` | [visualization/render_tour.py](../src/room_recon/visualization/render_tour.py) |

## 归并与删除

| 旧模块 | 去向或原因 |
|---|---|
| 主/extend.py | 并入 `feedforward/add_lower_views.py`，紧接下视裁切后追加视图，保留原编号 |
| 主/quicklook.py | 首相机对齐函数并入 `feedforward/export_aligned_clouds.py`，移除调试拼图 |
| 主/showcase_export.py | 并入 `feedforward/augment_scan_coverage.py`，直接调用补充点云导出 |
| 主/overlay.py | 标定读取并入 `sensor/fit_extrinsics.py`，移除手动对齐图 |
| 主/scene.py、主/plates.py | 点云载入与色图并入 `visualization/build_point_cloud_atlas.py`，移除旧报告截图及图版生成 |
| 主/cloud.py | 删除未参与 TSDF 流程的旧单点导出。体素融合和导出模块显式导入实际依赖 |
| 主/evidence.py、主/gpu_render.py、主/texture_page.py | 移除旧打包证据、报告专用离屏截图和旧静态纹理页生成脚本。实拍与纹理比较仍在评测和查看器中 |

留出时刻选择从 `coverage3d.py` 分离到 [holdout_split.py](../src/room_recon/feedforward/holdout_split.py)。检查点读写从 `train.py` 分离到 [checkpoints.py](../src/room_recon/gaussian/checkpoints.py)。[runtime.py](../src/room_recon/runtime.py) 为各阶段传递显式解析的路径，避免按旧目录名寻找相邻交付包。
