# 当前版本和适用范围

| 项目 | 当前值 |
|---|---|
| Python 包 | `C1_frax 1.0.7+c1` |
| 运行环境 | 支持 Python 3.11、3.12，推荐使用约束文件对应的 Python 3.12 |
| 输入 | BVH、SMPL-X |
| 目标和频率 | Walker C1 V2 固定假手版，31 轴，50 Hz |
| 默认转换模式 | `convert` 和 `batch` 均为 Refine A，`--mode fast` 用于预览 |
| 默认批处理调度 | CPU 与内存共享池 |
| 默认执行总时限 | 不限制，可用 `--budget` 为本次单条或整批设时限 |
| 默认脚接触 | `v2` |
| 默认中段精修时限 | Refine 的中段和专项候选不限时 |

## 安装包与源码

源码包提供 Python 源码、使用文档、依赖约束文件和 Walker C1 机器人资产。wheel 提供转换器和 Python 包内配置，机器人资产使用该 wheel 构建所用源码中的 `assets/C1`。输入动作、外部人体模型和参考几何按各自来源准备。 [安装](../README.md#安装和运行) · [输入](INPUTS.md)

在远程批处理使用的环境核对实际入口和所加载的包，再用同一环境派发。安装入口为 `C1_frax batch`。在源码目录也可用 `./C1_frax batch` 从当前源码运行，继续使用配套的 C1 资产和输入配置。

```sh
command -v C1_frax
python -c 'import sys, C1_frax; print(sys.executable); print(C1_frax.__file__)'
C1_frax batch --help
```

提交 `47efb7e` 在 `1.0.7+c1` 中加入 C1 腕部碰撞规则。早于该提交构建的同名 wheel 和源码包仍使用旧规则。需要当前规则时，用包含该提交的 Git 工作区安装，或使用从该源码构建的 wheel。

在运行转换器的 Python 环境中执行以下命令，确认已安装代码包含该规则。预期输出为 `same_arm_j5_j7_within_wrist_limits_v1`。

```sh
python -c 'from C1_frax.ankle_collision import SameArmWristRule; print(SameArmWristRule.policy)'
```

## 模型与解算

运行时加载 V2 固定假手版的 URDF、MJCF 和网格，导出沿用原有的 31 个关节名和顺序。V1 转换结果的续跑与复核需要匹配原资产，新生成的 V2 轨迹记录 V2 模型哈希。 [资产说明](../assets/C1/README.md)

Frax 初解以源躯干朝向和 C1 原始腰部限位建立肩部参考。肩部参考在完整时间线上选择连续的角度分支，Frax 再联解躯干、手臂、足部和支撑任务。逐帧姿态可在 `motion.initial.npz` 中复核。

`refine` 的保护手臂求解将手掌朝向和宽方向的权重提高到至少与手臂方向一致。J5 前臂旋转、J6 腕 Pitch 和 J7 腕 Roll 使用进入该阶段的姿态作为软参考。求解仍可调整全部 14 个手臂关节。手臂避碰和终验按同一规则处理同侧 J5 与 J7 壳体之间的碰撞配对。 [几何与验收规则](SAFETY_REPAIR_RULES.md#几何和时序)

`fast` 的 Frax 初解使用独立的躯干跟踪权重，默认审查初解后直接导出预览。 `motion.json` 中的 `initial_torso_alignment` 记录求解后的朝向误差，以及固定骨盆朝向、把源目标投到原版腰轴角度范围后得到的参考误差。这个参考用于诊断，未包含脚部支撑、碰撞或帧间速度约束。

终验范围覆盖离线运动学、配置的模型几何与有限间隔的帧间采样。真实硬件上的平衡、执行效果和动作库的适用性需要按使用场景独立验证。 [验收规则](SAFETY_REPAIR_RULES.md)
