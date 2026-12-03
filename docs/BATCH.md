# 批处理与续跑

## 清单

内置 `batch` 接受 BVH 输入，`source` 可填 `auto`、`lafan`、`soma` 或 `mocap`。SMPL-X 输入使用 `convert --source smplx`。批处理使用 JSON。每条记录包含唯一 `id`、`input`、`source` 和源文件的 SHA-256。路径可相对清单。以下命令用一条 mocap BVH 生成清单。

```sh
python - /path/to/input.bvh <<'PY'
import hashlib
import json
import sys
from pathlib import Path

source = Path(sys.argv[1]).resolve()
manifest = {'cases': [{'id': 'motion_01', 'input': str(source),
                       'source': 'mocap', 'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}]}
Path('manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
PY
```

## 模式和预算

```sh
C1_frax batch manifest.json outputs/batch-refine \
  --mode refine --workers auto
```

常规 `refine` 批次的每条动作默认给中段精修 0.7 秒 × 50 Hz 等效输入帧数。初解、末尾时序、限速补帧和终验分别计时。可用 `--repair-budget SECONDS` 指定每条动作的中段秒数，`--budget` 指定批次总时限，`--frax-timeout` 指定单条 worker 时限。

有限预算下，普通专项、A 的支撑相腿部与平台专项、跨脚重建分别最多 20、40、90 秒。显式使用 `--repair-budget unlimited` 时取消这三种候选时限和中段总时限。B、C 的 V8 单段上限另计。中段耗尽后按已采用轨迹完成收尾和终验。 [转换流程](PIPELINE.md)

`--segmented` 把已校验的 Frax 初解落盘后交给单独的精修进程。`--capacity-scheduler` 可按 CPU 和内存预算派发初解和精修任务。用 `C1_frax batch --help` 查看资源配置参数。

## CPU 与内存共享池

安装后可用 `C1_frax_pool` 运行 Fast 或 Refine A。也可在已配置的 Python 环境调用 `python -m C1_frax.memory_pool_batch`。共享池按阶段发放和归还 CPU、内存额度，复用通过哈希核验的基础模型及带脚部凸包的碰撞模型。几何复检默认串行，`--audit-workers 2` 可在资源允许且全片至少 96 帧时借用辅助进程。结果、准入和回收分别记录在 `status.json` 和 `memory_events.jsonl`。

```sh
C1_frax_pool manifest.json outputs/pool-fast --mode fast
C1_frax_pool manifest.json outputs/pool-fast --mode fast --resume
C1_frax_pool manifest.json outputs/pool-refine --mode refine --repair-budget unlimited
```

共享池可接收在清单中标为 `smplx` 的输入，其人体准备参数与单条转换相同。续跑使用原清单、模式及选项，校验已经完成的产物，并对中断的 Refine A 项验证检查点身份及文件哈希。

批次 `accepted.json` 收录完全通过和带姿态备注通过的训练产物，逐条记录 `quality_status`、`pose_notes` 和文件哈希。共享池续跑时，可对经过产物校验的旧版带备注结果从原 `motion.npz` 补导训练文件。

## 续跑与诊断

常规批次使用原清单、原输出目录和原转换选项追加 `--resume`。核对输入、源码和模型后，已完成项可以保留。单条动作可用 `convert --continue-from` 从报告指定的检查点接续并写入新目录。`--recheck-from` 在兼容的代码更新后重新验收和生成候选队列。仍有残差的 V8 超时段可在续跑时重试。

批次状态为完成时，逐条查看 `frax/pipeline.md` 的「精修状态」。若报告提示该条动作的精修总预算耗尽且仍有任务，按原输入和转换选项用 `--continue-from` 接续该动作，并用 `--repair-budget` 指定下一轮新增的秒数。若报告只记录了单窗超时或候选拒收，先查看 `repair.json` 中对应的窗口和原因。 [单条续跑示例](../README.md#精修预算用完后续跑)
