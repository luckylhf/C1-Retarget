# Walker C1 V2 固定假手模型

运行时读取 Walker_C1_Model_All 提交 `3e9d5754e0b25d2ae4fec2aec97e0228a833b3fc` 中 `V2/` 的固定假手版 [URDF](urdf/walker_c1_with_dummyhands.urdf)、[MJCF](mujoco/walker_c1_with_dummyhands.xml) 和它们引用的 66 个 STL。整机质量为 54.88002316 kg。C1_frax 在 `robot_profile.py` 把求解器使用的身体角色映射到上游名称。 [资产来源和许可](NOTICE.md)

活动关节为双腿各 6 轴、腰 3 轴、双臂各 7 轴，以及头部 yaw、pitch，共 31 轴。两只假手是固定装配。轨迹按 [model.json](model.json) 的 `joint_names` 顺序导出原始关节名，例如 `L_hip_pitch_joint`。MuJoCo 按关节名查找 qpos 和电机。

V2 更新了双侧髋 Pitch、膝 Pitch、肩 Pitch 和肩 Roll 的位置限位。双膝范围为 `[0, 2.583] rad`，`home` 姿态的双膝为 0 rad。速度和额定力矩上限沿用上一版的数值，各轴参数见 [model.json](model.json)。

头部目标取人体头部相对躯干朝向，投影到 C1 的 yaw、pitch 两轴。BVH 缺少 `Head` 关节时使用躯干相对零位。两轴速度上限均取自原始 URDF 的 5.24 rad/s。

离线碰撞检查使用上游声明的装配排除，并对同侧足与小腿、同侧 J5 前臂壳与 J7 腕滚转壳应用各自的限位内排除规则。 [几何与验收规则](../../docs/SAFETY_REPAIR_RULES.md#几何和时序)

MuJoCo 每只脚采用 7 根按 V2 足形拟合的原生胶囊，半径 11.5 mm，最长胶囊含端帽为 224 mm。URDF 用 `<cylinder>` 记录胶囊的半径和直段长度。离线转换从 V2 脚部外形计算整脚凸包，用于落脚、穿透和场景碰撞检查。上游独立整脚凸包随包保存在 [meshes/foot_hulls](meshes/foot_hulls/)。

在项目根目录用对应上游快照重建模型、网格和清单。

```sh
python assets/C1/tools/build_assets.py --source /path/to/Walker_C1_Model_All/V2
```
