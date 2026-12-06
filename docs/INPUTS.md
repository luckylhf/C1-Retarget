# 输入、接触与输出

## BVH

`--source` 可选 `lafan`、`soma`、`mocap` 或 `auto`，按人体骨架约定选择。`--bvh-units` 默认 `cm`，也接受 `m` 或 `mm`。`--bvh-translations` 默认 `absolute`，位置通道值替换对应轴的 `OFFSET`。选择 `offset` 时，位置通道值叠加到 `OFFSET`。单位和位置通道约定按源数据指定。脚接触默认 `v2`，可用 `--foot-contact v1` 对照。

`--source auto` 会把 100STYLE 的 XSens 骨架识别为 `mocap`，也可以显式指定 `--source mocap`。转换时按 XSens 静止姿态约定建立手掌和前臂横轴，速度审查与断点检测使用同一套关节映射。双侧标定方法记录在 `motion.json` 的 `source_calibration`。

### LaFAN 和 SOMA 人体参考几何

LaFAN 使用 `lafan1_surfaces.json`，需要 `bones`、`semantic_bones` 和 `feet`。SOMA 使用 `soma_surfaces.json`，需要 `bones` 和 `semantic_bones`。这些表由原始人体模型提取，使用 Git 源码或安装包时均需单独准备。复用已有参考表时，按 C1 的字段要求核对。

C1 默认查找包内的 `v8/reference/`，源码工作区对应 `src/C1_frax/v8/reference/`。参考表放在其他目录时，设置 `C1_FRAX_SOURCE_GEOMETRY` 为 JSON 所在目录。显式设置的目录优先。 [几何来源与配置](../src/C1_frax/v8/reference/SOURCE_GEOMETRY.md)

## 输入审查

BVH 和 SMPL-X 在重采样前检查整条原生序列，在输出采样网格上再查一遍。邻域跳变使用 4 倍步幅及 0.65 m/s、120°/s 的工程去噪底线。50 Hz 下这两个底线相当于每帧约 1.3 cm 和 2.4°。原生跳变与处置写在 `motion.source_review.json` 的 `events`。50 Hz 复检将邻域证据和对应的已检查原生帧对照。确认由重采样引入的跳变时，固定两端并以原生帧重建。无法重建的异常会阻止训练导出。处置记录保存在 `resampled`，包含采样帧号和对应原帧号。

- **首尾异常。** 与内侧连续动作明显断开的端点帧从工作序列剔除。
- **中间异常。** 检查单帧与连续多帧异常，也检查发生在单个关节或多个关节的跳变。用两侧姿态作固定端点，位移线性插值，转角用 SLERP。已满足成对往返条件的单帧尖峰用紧邻的两帧作锚点，按成对判据试修并复检接缝。短段试修范围随原生帧率换算，按约 0.2 秒计算且至少允许 3 帧，例如 30 Hz 为 6 帧，50 Hz 为 10 帧。整帧或单关节重复停滞时，用恢复后的位移与两侧速度交叉验证，符合证据才重建。固定骨架通道按其约束处理。
- **待复核。** 连续的快速动作、证据不足的轻微提示和未通过复检的候选保留原始样本。`motion.source_review.json` 记录各处采用或保留的理由，具有相邻样本佐证且未解决的跳变会阻止训练导出。仅达到宽邻域候选门槛的变化保留供复核。同向快慢变化保留原始姿态，达到幅度筛查门槛时记为复核提示。该策略要求段内各步与前后邻步的向量内积均为正，且前后邻步也同向。人体速度依据和固定骨架、采样丢失等证据分别检查。

相邻或重叠的异常在 `motion.source_review.json` 的 `anomaly_segments` 中按原始帧归并，列出涉及的通道、修复帧和待复核项。工作序列的裁剪与修复均保留原始文件和源帧号。轨迹的 `source_frame_float` 可追溯到原帧；仅截取短输出时，源审查仍检查整条输入。

### 人体速度复核

原始与重采样的人体速度单独记录在各自的 `human_speed`。超出参考线只生成复核记录。报告列出实际使用的测点及条件不足的项目。

| 测量 | 复核值 | 适用范围 |
| --- | --- | --- |
| 根部水平速度 | 12.34 m/s | 声明整条为无助力地面跑动时应用。单条用 `--ground-running`，BVH 批次可在对应清单条目声明 `"ground_running": true`。 [世界田联表 D](https://worldathletics.org/download/downloadnsa?filename=31514203-6724-455e-906c-ef931384c656.pdf&urlslug=biomechanical-analysis-of-the-sprint-and-hurd) |
| 骨盆竖轴转速 | 2,052°/s | 只比较直立且与躯干同步的竖轴旋转。数值由整人冰上自转 342 rpm 换算。 [吉尼斯纪录](https://www.guinnessworldrecords.com/world-records/fastest-spin-ice-skating) |
| 伸膝角速度 | 2,200°/s | 用髋、膝、踝测点及大腿姿态估计屈伸轴，只比较伸展方向。原始研究最高散点约 2,170–2,180°/s。 [踢球研究图 6](https://link.springer.com/article/10.1007/s12283-024-00458-4#Fig6) |
| 手脚末端世界速度 | 25 m/s | 工程复核参考。测点由模型提供，例如 SMPL-X 手腕和前脚掌。 [拳击研究图 1](https://ojs.ub.uni-konstanz.de/cpa/article/download/4491/4179) · [足球脚趾速度表 2](https://www.jssm.org/volume01/iss3/cap/jssm-01-72.pdf) |

机器人输出的根部孤立跳变、额外下坠和精修速度余量分别配置，当前各自使用 3.5 cm 的等效初值。精修速度余量按采样率换算，30 Hz 为 1.05 m/s，50 Hz 为 1.75 m/s。31 轴速度按目标模型 URDF 终验。

## SMPL-X

使用 `--source smplx`。`auto` 会将 `.npz`、`.pt` 和 `.pkl` 交给 SMPL-X 读取器，文件内容须为单人的连续人体参数。最少 3 帧，姿态使用弧度轴角，平移使用米。分字段输入需要根朝向 `global_orient` 或 `root_orient`（`T×3`）、`body_pose` 或 `pose_body`（`T×63`），以及 `transl`、`trans` 或 `translations`（`T×3`）。也可用 `T×66` 或 `T×165` 的 `poses` 提供姿态，并单独提供平移。`T` 为帧数。

人体几何在含 PyTorch、SMPL-X、NumPy 和 SciPy 的 Python 子进程中准备。用 `--smplx-python` 或 `SMPLX_PYTHON` 指定解释器，用 `--body-models` 或 `SMPLX_MODEL_DIR` 指定包含 `smplx/` 的模型父目录，例如其中有 `smplx/SMPLX_NEUTRAL.npz`。源码目录的 `./C1_frax` 启动器可从 `.venv/smplx-env` 和 `.venv/smplx-models` 软链接查找默认值。用已安装的 `C1_frax` 命令时，使用上述参数或环境变量配置路径。

通用文件缺少帧率、上轴或单位元数据时，用实际值填写 `--input-fps`、`--up-axis` 或 `--units m`。GVHMR 的 `smpl_params_global` 使用 Y-up 和米的约定，帧率缺失时仍需提供。支持 `check-input` 先核对容器、字段及元数据。该命令只校验人体参数，模型和实际支撑证据在转换时检查。以下通用示例假设输入为 30 Hz、Y 轴向上、平移单位为米。

```sh
C1_frax check-input /path/to/human.npz --input-fps 30 --up-axis y --units m
C1_frax convert /path/to/human.npz outputs/smplx_preview \
  --source smplx --mode fast --input-fps 30 --up-axis y --units m \
  --body-models /path/to/body_models
```

`--grounding` 默认 `off`。需要校正 GVHMR 视频动作的共同垂直漂移时，可用 `--grounding contact`。该选项要求输入有 `static_confidence` 或 GVHMR 静止分数，并且有足够的低脚支撑观测。缺少证据时转换会报错。以下使用随仓库提供且带相应数据的 GBTC 示例。

```sh
C1_frax convert examples/smplx/gbtc/gbtc.pt outputs/gbtc_refine \
  --source smplx --input-fps 30 --grounding contact \
  --body-models /path/to/body_models
```

## 机器人模型与接触

源码包的模型在 `assets/C1`，包含可视 STL、碰撞几何及模型配置。安装后用 `C1_FRAX_ASSETS` 指向匹配资产目录。足部接触由脚跟和脚尖相对地面的高度、速度、稳定帧数和脚锚位移推断，输出全脚掌、脚尖、脚跟或摆动。可信身体支撑根据固定、滚动或滑动相位分别约束。腾空和未确认的抬高支撑进入高度保护。

### 场景盒体

单条精修可用 `C1_frax convert input.bvh outputs/refine --mode refine --scene scene.json` 读入实测轴对齐盒体。使用机器人导出坐标系，Z 轴向上，单位为米。`provenance` 填测量来源。每个盒体使用唯一 `id`，`center_m` 为三轴中心，`half_size_m` 为各轴正的半长。

```json
{
  "frame": "robot_export_world_z_up_metres",
  "provenance": "现场测量记录",
  "boxes": [
    {"id": "platform", "center_m": [1.0, 0.0, 0.15], "half_size_m": [0.4, 0.3, 0.15]}
  ]
}
```

## 输出

| 文件 | 用途 |
|---|---|
| `motion.npz` | 50 Hz 回放轨迹。`root_pos` 为根部位置，`root_rot` 为 `xyzw` 四元数，`dof_pos` 为 31 列关节位置。 |
| `motion.pkl` | 同一条轨迹的 PKL 格式，供本地工具读取。只加载自己生成或可信来源的文件。 |
| `source_time_s`、`source_frame_float` | `motion.npz` 中的源时间和原生帧号。存在独立时间适配记录时另存 `motion.time_map.npz`。 |
| `motion.source_review.json` | 原生输入与重采样的审查、修复及待复核位置 |
| `motion.stage_*.npz`、`motion.full_chain.json` | 初解、落地及触发时的保护式 Frax 各阶段 |
| `repair.json` | 运行专项精修时记录局部候选的执行顺序和采纳结果。B、C 的 V8 段另见 `cascade_segments.json`。 |
| `pipeline.md`、`quality.json`、`run.json` | 可读处理报告、独立终验和运行记录 |
| `training.npz` | 精修得到 `accepted` 或 `accepted_with_notes` 时导出的 50 Hz 轨迹，包含 `quality_status` 和 `pose_notes`。`joint_pos` 为 31 列关节位置，`body_pos_w` 为 `(T, 1, 3)` 的根部位置，`body_quat_w` 为 `(T, 1, 4)` 的 `wxyz` 四元数。`body_names` 只含 `base_link`。 |

两种 NPZ 的关节列均按 `joint_names` 读取。新任务默认 Refine A。显式选择 `--mode fast` 会生成供回放的 `motion.npz`，训练文件由通过验收的精修任务导出。 [验收状态与排查](VALIDATION.md#按验收状态处理)
