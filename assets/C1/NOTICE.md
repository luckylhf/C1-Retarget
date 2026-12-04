# 资源来源与许可说明


## 1、许可

身体来源于 `walker_astron_description`，左右手来源于 `ubt_left_hand_v3_lite_description`、`ubt_right_hand_v3_lite_description`。这三个源 ROS 包均在各自 `package.xml` 中声明 Apache License 2.0。
本包以 V2 原始本体的关节和惯性参数为基础，提供整机装配、显示配色、腕部去针、脚底碰撞和 MuJoCo 场景。DH116S 手部网格和联动参数来自厂家左右手模型，交付模型按从动限位收紧了拇指驱动行程。带法兰的安装链来自雷塞整机源包，其包清单声明 Apache License 2.0 和 BSD。

本包的 C1 整合部分按 Apache License 2.0 分发，全文见 [LICENSE](LICENSE)。现有 DH116S 厂家资料的左右手 `package.xml` 仅声明 `BSD`，未提供具体版本、版权归属和完整条款。这些信息需以厂家提供的完整许可文件为准。


## 2、免责与商标

本包按"现状"提供，不附带任何明示或默示担保，包括但不限于适销性、特定用途适用性和不侵权的担保。

源包维护人信息仅表示上游来源，不表示其已审阅、认可或维护本整合包。Walker、Tienkung、UBT 等名称与商标归各自权利人所有，本仓库仅用于模型资源的技术说明，不表示任何关联、赞助或背书关系。

## 3、维护与联系

- 仓库：<https://github.com/luckylhf/Walker_C1_Model_All>
- 整合：loong `<luckylhf@21cn.com>`（仅指向上游模型，不代表本整合包）

最后更新：2026-12-03
