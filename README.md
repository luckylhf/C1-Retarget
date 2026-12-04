# C1-Retarget工具 【1.0.7+c1】

将 BVH 或 SMPL-X 人体动作转换为 Walker C1 V2 固定假手版的 50 Hz、31 轴轨迹。默认使用 `fast` 预览动作。使用 `refine` 转换并验收训练轨迹时，默认走精修路线 A。

## 安装和运行

推荐 Python 3.12。在解压后的源码包或 Git 工作区根目录执行。安装从 Python 包索引获取求解依赖。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -c requirements-lock.txt .
export C1_FRAX_ASSETS="$PWD/assets/C1"
```

从 wheel 安装时，将安装命令中的 `.` 替换成 wheel 路径，并将 `C1_FRAX_ASSETS` 指向该 wheel 构建所用源码中的 `assets/C1`。约束文件也在源码根目录。使用同名的 `1.0.7+c1` 安装包时，请核对构建是否包含提交 `47efb7e` 引入的腕部碰撞规则。需要当前规则时，以上面的命令从当前 Git 工作区安装。 [检查已安装的规则](docs/CURRENT_VERSION.md#安装包与源码) · [机器人资产](assets/C1/README.md)

使用 LaFAN 或 SOMA 输入时，按来源说明准备对应的参考几何，并设置 `C1_FRAX_SOURCE_GEOMETRY`。 [源几何和模型](docs/INPUTS.md)

## 转换 BVH

先用一小段确认源骨架、单位和位置通道约定。示例使用 `mocap` 骨架、厘米和绝对位置通道。请按实际输入选择 `mocap`、`lafan` 或 `soma`。每次转换使用新输出目录。 [BVH 选项](docs/INPUTS.md#bvh)

```sh
C1_frax convert /path/to/input.bvh outputs/bvh_preview \
  --source mocap --mode fast --bvh-units cm --bvh-translations absolute \
  --max-frames 60 --repair-budget 20

C1_frax convert /path/to/input.bvh outputs/bvh_refine \
  --source mocap --mode refine --bvh-units cm --bvh-translations absolute
```

回放优先使用 `frax/motion.npz`。验收状态和未解决事项见 `frax/pipeline.md` 与 `frax/quality.json`。`review` 轨迹供预览和排查。`refine` 通过终验后另写 `frax/training.npz`。预览和续跑工具只应读取可信来源的机器人 PKL。 [输出与排查](docs/VALIDATION.md)

## 转换 SMPL-X

如使用同一 Python 环境，在已安装转换器的环境中执行以下命令。权重按 SMPL-X 许可获取，并放在权重父目录的 `smplx/` 下。`--input-fps` 按源数据实际帧率填写。

```sh
python -m pip install "torch>=2.6" "smplx==0.1.28"
C1_frax convert /path/to/input.pt outputs/smplx_refine \
  --source smplx --mode refine --input-fps 30 --grounding contact \
  --body-models /path/to/body_models
```

如已有独立的 SMPL-X 环境，可通过 `--smplx-python` 指定其解释器。 [SMPL-X 选项](docs/INPUTS.md#smpl-x)

## 脚部几何与碰撞检查

离线转换以 V2 脚部外观网格的整脚凸包为准，用同一套脚部几何确定落脚高度、检查脚地穿透、判断脚与脚或腿的自碰，以及检查 `--scene` 中脚与平台的碰撞。上游左右独立凸包 STL 随资产提供。 [机器人资产](assets/C1/README.md)

离线自碰和 `--scene` 平台碰撞配对会排除仿真用的脚底圆柱和胶囊。全身自碰模式使用整脚凸包，覆盖脚背、鞋侧及脚与腿。随包 MJCF 用每脚 7 根 V2 胶囊计算仿真接触。

腕部和脚踝的条件碰撞豁免见 [几何与验收规则](docs/SAFETY_REPAIR_RULES.md#几何和时序)。

## 精修路线和预算

### 精修流程 A、B、C

`--refine-flow` 用于 `--mode refine`。在该模式下，`convert` 和 `batch` 省略 `--refine-flow` 时均走 A。测试 B、C 时，用 `--mode refine --refine-flow B` 或 `--mode refine --refine-flow C`，分别写入新目录。

| 路线 | 精修调度 |
|---|---|
| **A · 默认路线** | 按接触相位和残差派发专项，包含足腿联解、跨脚重建和平台脚锚候选。 |
| **B · 测试线** | 先处理优先落地窗口，再交替派发专项和 V8 连续段，最后用余量做时序修复。 |
| **C · 测试线** | 按支撑相位联解同窗的脚腿净空、碰撞和身体支撑，按残差及专项进展派发 V8。 |

三条精修路线共用输入审查、Frax 初解、保护约束和终验。 [完整流程](docs/PIPELINE.md)

`refine` 默认按原始整条动作换算到 50 Hz 的总帧数 × 0.7 秒限制中段专项。初解、时序收尾、限速补帧和终验分别计时。`--repair-budget` 接受秒数，`unlimited` 取消中段总时限及三类专项候选的 20、40、90 秒上限。`--budget` 可限制整次转换或整个批次。 [批处理与预算](docs/BATCH.md)

### 精修预算用完后续跑

当 `frax/pipeline.md` 的「精修状态」显示共享时限耗尽且还有任务，在同一构建下保留源文件、模型和转换选项，用 `--continue-from` 指向报告中的检查点，用 `--repair-budget` 增加本轮时限。B 或 C 的检查点须显式指定相同路线。

```sh
C1_frax convert /path/to/input.bvh outputs/bvh_round2 \
  --source mocap --mode refine --bvh-units cm --bvh-translations absolute \
  --continue-from outputs/bvh_refine/frax --repair-budget 900
```

如果报告将检查点标为 `pre_final_retime`，使用 `outputs/bvh_refine/frax/pre_final_retime`。 [读报告与处理残余问题](docs/VALIDATION.md)

## 参考

- [当前版本和适用范围](docs/CURRENT_VERSION.md)
- [输入、接触与输出字段](docs/INPUTS.md)
- [处理流程](docs/PIPELINE.md) · [编号流程图](docs/REFINE_FLOWCHART.html)
- [候选采用与验收规则](docs/SAFETY_REPAIR_RULES.md)
- [批处理与续跑](docs/BATCH.md)
- [第三方来源与许可](THIRD_PARTY.md)
