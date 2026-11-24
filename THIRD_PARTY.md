# 第三方来源与许可

代码、机器人资产和人体模型分别遵循各自许可。

## Frax

源码包和 wheel 安装时从 Python 包索引获取 Stanford ASL 的 `frax[ik]==0.2.0`。 [Frax 依赖](https://pypi.org/project/frax/0.2.0/)

MIT 许可及版权声明见 [FRAX_LICENSE](docs/FRAX_LICENSE)。每次转换记录实际导入的 Frax Python 源码哈希。

## 转换与检查组件

`src/C1_frax/v8` 及部分姿态、速度检查模块源自 Dex-SuperMimic 的 V8 转换组件。继承版本为 `V8_cpu_coupled_arms_20261105`，来源记录见 [provenance.json](src/C1_frax/v8/provenance.json)，继承许可保留于 [LICENSE](LICENSE)。本项目对输入适配、求解和修复作了修改，当前代码与原始快照不同。

GMR 和 NVIDIA 的声明保留于 `src/C1_frax/v8/reference/`。

SOMA 校准使用 NVIDIA SOMA Retargeter 提交 `cbdb2b494a2af82137bf9b6f15122d60167281c4` 的两个文件。`soma_zero.bvh` 是上游静态校准帧 `soma_zero_frame0.bvh` 的副本。`soma_contact_config.json` 提供脚部标记和接触参数。 [零姿态校准](https://github.com/NVIDIA/soma-retargeter/blob/cbdb2b494a2af82137bf9b6f15122d60167281c4/soma_retargeter/assets/soma/soma_zero_frame0.bvh) · [接触配置](https://github.com/NVIDIA/soma-retargeter/blob/cbdb2b494a2af82137bf9b6f15122d60167281c4/soma_retargeter/assets/soma/contact_processing/soma_contact_config.json) · [NVIDIA 许可证](src/C1_frax/v8/reference/NVIDIA/LICENSE)

## 机器人资产

Walker C1 的 URDF、MJCF 和网格位于 `assets/C1/`，随源码分发包提供。使用 Python wheel 时，通过 `C1_FRAX_ASSETS` 指向相同构建的资产目录。模型来源与 Apache 2.0 许可见 [上游声明](assets/C1/NOTICE.md)。

## 人体参考几何与模型

`lafan1_surfaces.json` 和 `soma_surfaces.json` 是源人体参考几何表。客户源码分发包和 wheel 均排除这两份文件。使用者须按对应来源条款准备所需的表，并把 `C1_FRAX_SOURCE_GEOMETRY` 指向表所在目录。 [来源及适用条款](src/C1_frax/v8/reference/SOURCE_GEOMETRY.md)

SMPL-X 人体模型参数不随项目分发，须从 [SMPL-X 官方网站](https://smpl-x.is.tue.mpg.de/) 按其许可获取。

## 输入数据

仓库的回归测试动作由测试代码生成。请自行获取有权使用的人体动作，并将输入数据、转换轨迹和报告留在本地的 `examples/` 或 `outputs/` 下。公开分享前，按原始素材的许可核对原始数据及转换结果的分发权限。
