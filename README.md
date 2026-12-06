# C1-Retarget工具 【1.0.7+c1】

将 BVH 或 SMPL-X 人体动作转换为 Walker C1 V2 固定假手版的 50 Hz、31 轴轨迹。单条 `convert` 和批量 `batch` 默认走 Refine A，时间不限制。通过终验的动作自动导出 `training.npz`。快速预览时显式指定 `--mode fast`。

## 安装和运行

推荐 Python 3.12。在解压后的源码包或 Git 工作区根目录执行。安装从 Python 包索引获取求解依赖。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -c requirements-lock.txt .
export C1_FRAX_ASSETS="$PWD/assets/C1"
```

从 wheel 安装时，将安装命令中的 `.` 替换成 wheel 路径，并将 `C1_FRAX_ASSETS` 指向该 wheel 构建所用源码中的 `assets/C1`。约束文件也在源码根目录。使用同名的 `1.0.7+c1` 安装包时，请核对构建是否包含提交 `47efb7e` 引入的腕部碰撞规则。需要当前规则时，以上面的命令从当前 Git 工作区安装。 [检查已安装的规则](docs/CURRENT_VERSION.md#安装包与源码) · [机器人资产](assets/C1/README.md)

使用 LaFAN 或 SOMA 输入时，先准备对应的 C1 人体参考几何表。放在默认位置以外时，设置 `C1_FRAX_SOURCE_GEOMETRY`。 [参考表和目录](docs/INPUTS.md#lafan-和-soma-人体参考几何)

## 日常命令

```sh
C1_frax convert input.bvh outputs/refine  # 单条，默认精修，时间不限制
C1_frax batch manifest.json outputs/batch  # 批量，默认精修，共享池，时间不限制
C1_frax convert input.bvh outputs/preview --mode fast
C1_frax batch manifest.json outputs/timed --budget 10m  # 整批限时 10 分钟
C1_frax batch manifest.json outputs/timed --resume  # 续跑，本次时间不限制
```

新任务使用新输出目录。`--budget` 限制本次执行的总耗时，包含输入准备、资源等待、求解和终验。可用正数秒数，也可加 `s`、`m`、`h`，例如 `10m` 和 `600` 表示相同时限。设置时限的普通批次继续使用共享池。到期停止派发和计算，允许短暂写盘，并保留已验收结果。续跑沿用原模式与转换选项，总时限按本次命令计算。 [时限和恢复规则](docs/BATCH.md#续跑与诊断)

日常参数见 `C1_frax convert --help` 和 `C1_frax batch --help`。输入适配与求解、调度参数可用对应命令的 `--help-all` 查看。 [远程运行入口核对](docs/CURRENT_VERSION.md#安装包与源码)

## 转换 BVH

BVH 默认自动识别骨架，按厘米和绝对位置通道读取。需要指定骨架或单位时按实际输入设置。每次转换使用新输出目录。 [BVH 选项](docs/INPUTS.md#bvh)

```sh
C1_frax convert /path/to/input.bvh outputs/bvh_refine  # 单条，默认精修，时间不限制

C1_frax convert /path/to/input.bvh outputs/bvh_preview --mode fast
```

显式选择 `--mode fast` 时，程序执行输入审查、快速 Frax 初解和轨迹审查，导出 `frax/motion.npz` 供回放，状态为 `review`。验收状态和未解决事项见 `frax/pipeline.md` 与 `frax/quality.json`。精修结果达到 `accepted` 或 `accepted_with_notes` 时另写 `frax/training.npz`。预览和续跑工具只应读取可信来源的机器人 PKL。 [输出与排查](docs/VALIDATION.md)

## 转换 SMPL-X

以下用仓库自带的 30 Hz GVHMR 示例展示同一 Python 环境的用法。权重按 SMPL-X 许可获取，并放在模型父目录的 `smplx/` 下。

```sh
python -m pip install "torch>=2.6" "smplx==0.1.28"
C1_frax convert examples/smplx/gbtc/gbtc.pt outputs/gbtc_refine \
  --source smplx --input-fps 30 --grounding contact \
  --body-models /path/to/body_models
```

已有独立的 SMPL-X 环境时，可用 `--smplx-python` 指定解释器。处理其他输入前，先核对帧率、上轴和单位。需要启用接地修正时，再确认输入含静止置信度。 [通用输入和校验用法](docs/INPUTS.md#smpl-x)

## 首次批处理

将 `/path/to/bvh_dir` 换成存放多条 BVH 的目录。按文件名排序收集该目录中的 BVH 文件，为每条动作自动计算 SHA-256，然后启动批次。示例自动识别骨架。若已有 `manifest.json`，请为新清单使用新文件名。

```sh
python - /path/to/bvh_dir manifest.json <<'PY' &&
import hashlib
import json
import sys
from pathlib import Path

folder, manifest = map(Path, sys.argv[1:])
if not folder.is_dir():
    raise SystemExit(f'输入目录不存在：{folder}')
inputs = sorted(path for path in folder.resolve().iterdir()
                if path.is_file() and path.suffix.lower() == '.bvh')
if not inputs:
    raise SystemExit(f'未找到 BVH 文件：{folder}')

cases = []
for number, path in enumerate(inputs, start=1):
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    cases.append({'id': f'motion_{number:05d}', 'input': str(path),
                  'source': 'auto', 'input_sha256': digest})
with manifest.open('x', encoding='utf-8') as stream:
    json.dump({'cases': cases}, stream, ensure_ascii=False, indent=2)
    stream.write('\n')
PY
C1_frax batch manifest.json outputs/batch_refine  # 批量，默认精修，共享池，时间不限制
```

批处理默认用 CPU 与内存共享池。`accepted.json` 列出通过终验的训练文件和哈希。为批次启用快速预览时加 `--mode fast`。SMPL-X 可在清单中标为 `source: "smplx"`，按源数据补充帧率、坐标轴或单位。 [批处理输入与续跑](docs/BATCH.md)

## 脚部几何与碰撞检查

离线转换以 V2 脚部外观网格的整脚凸包为准，用同一套脚部几何确定落脚高度、检查脚地穿透、判断脚与脚或腿的自碰，以及检查 `--scene` 中脚与平台的碰撞。上游左右独立凸包 STL 随资产提供。 [机器人资产](assets/C1/README.md)

离线自碰和 `--scene` 平台碰撞配对会排除仿真用的脚底圆柱和胶囊。全身自碰模式使用整脚凸包，覆盖脚背、鞋侧及脚与腿。随包 MJCF 用每脚 7 根 V2 胶囊计算仿真接触。

腕部和脚踝的条件碰撞豁免见 [几何与验收规则](docs/SAFETY_REPAIR_RULES.md#几何和时序)。

## 精修路线和预算

### 精修流程 A、B、C

`convert` 和 `batch` 默认走 A。测试 B、C 时，分别用 `--refine-flow B` 或 `--refine-flow C` 写入新目录。

| 路线 | 精修调度 |
|---|---|
| **A · 默认路线** | 按接触相位和残差派发专项，包含足腿联解、跨脚重建和平台脚锚候选。 |
| **B · 测试线** | 先处理优先落地窗口，再交替派发专项和 V8 连续段，最后用余量做时序修复。 |
| **C · 测试线** | 按支撑相位联解同窗的脚腿净空、碰撞和身体支撑，按残差及专项进展派发 V8。 |

三条精修路线共用输入审查、Frax 初解、保护约束和终验。 [完整流程](docs/PIPELINE.md)

高级选项 `--repair-budget SECONDS` 限制每条动作的中段精修时间。Refine 默认用 `unlimited`，中段和专项候选均不限时。设置中段时限时，普通专项、A 的支撑相腿部与平台专项、跨脚重建分别受 20、40、90 秒的候选上限约束。初解、时序收尾、限速补帧和终验分别计时。B、C 的 V8 单段时限单独计算。 [批处理与预算](docs/BATCH.md)

### 精修预算用完后续跑

当 `frax/pipeline.md` 的「精修状态」显示共享时限耗尽且还有任务，在同一构建下保留源文件、模型和转换选项，用 `--continue-from` 指向报告中的检查点，用 `--repair-budget` 增加本轮时限。B 或 C 的检查点须显式指定相同路线。

```sh
C1_frax convert /path/to/input.bvh outputs/bvh_round2 --source mocap \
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
