# Walker C1 固定假手模型

运行时直接读取 Walker_C1_Model_All 提交 `e1cabcf204f9c1171f67a4df346fb76a79d3a331` 的固定假手版 [URDF](urdf/walker_c1_with_dummyhands.urdf)、[MJCF](mujoco/walker_c1_with_dummyhands.xml) 和它们引用的 68 个 STL。C1_frax 在 `robot_profile.py` 把求解器使用的身体角色映射到上游名称。 [资产来源和许可](NOTICE.md)

活动关节为双腿各 6 轴、腰 3 轴、双臂各 7 轴，以及头部 yaw、pitch，共 31 轴。两只假手是固定装配。轨迹按 [model.json](model.json) 的 `joint_names` 顺序导出原始关节名，例如 `L_hip_pitch_joint`。MuJoCo 按关节名查找 qpos 和电机。

头部目标取人体头部相对躯干朝向，投影到 C1 的 yaw、pitch 两轴。BVH 缺少 `Head` 关节时使用躯干相对零位。两轴速度上限均取自原始 URDF 的 5.24 rad/s。网格碰撞检查使用上游声明的装配排除，同侧脚与小腿沿用踝关节限位内的条件排除。

MuJoCo 中每只脚由 7 根半径 11.5 mm 的原生胶囊计算物理接触，假手使用独立的碰撞凸包。URDF 用 `<cylinder>` 记录胶囊的半径和直段长度。离线转换从脚部外观网格生成整脚凸包，用于落脚、穿透和场景碰撞检查，离线碰撞配对会排除脚底圆柱和胶囊。

在项目根目录用对应上游快照重建模型、网格和清单。

```sh
python assets/C1/tools/build_assets.py --source /path/to/Walker_C1_Model_All
```
