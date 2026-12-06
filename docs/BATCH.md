# 批处理与续跑

## 清单

批处理使用 JSON。每条记录包含唯一 `id`、`input`、`source` 和源文件的 SHA-256。路径可相对清单。共享池接受 BVH 和 SMPL-X，BVH 来源可填 `auto`、`lafan`、`soma` 或 `mocap`。普通调度接受 BVH。以下命令用一条 mocap BVH 生成清单。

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

`C1_frax batch` 默认使用与 `C1_frax_pool` 相同的共享池调度，两个入口省略 `--mode` 时都走 Refine A，需要预览级快跑时显式指定 `--mode fast`。Linux 上只有经 `C1_frax batch` 派发时才建独立的 cgroup 内存限额 scope；独立的 `C1_frax_pool` 只靠共享池自身的内存水位和准入控制，没有硬上限。启动时打印实际选用的调度器和模式。需要普通调度时可用 `--scheduler managed`。指定共享池不支持的普通调度选项时，`C1_frax batch` 会按该选项选择普通调度。已有批次的 `--resume` 按输出目录中的批次记录选择调度器。

`refine` 批次的每条动作默认给中段精修 0.7 秒 × 50 Hz 等效输入帧数。初解、末尾时序、限速补帧和终验分别计时。可用 `--repair-budget SECONDS` 指定每条动作的中段秒数。需要整批总时限时指定 `--budget`，需要单条 worker 时限时指定 `--frax-timeout`，这两项选择普通调度。

有限预算下，普通专项、A 的支撑相腿部与平台专项、跨脚重建分别最多 20、40、90 秒。显式使用 `--repair-budget unlimited` 时取消这三种候选时限和中段总时限。B、C 的 V8 单段上限另计。中段耗尽后按已采用轨迹完成收尾和终验。 [转换流程](PIPELINE.md)

`--segmented` 把已校验的 Frax 初解落盘后交给单独的精修进程。`--capacity-scheduler` 可按 CPU 和内存预算派发初解和精修任务。用 `C1_frax batch --help` 查看资源配置参数。

普通调度默认以 2.75 GiB 常驻内存加逐帧估算作为冷启动下限，另有 2.75 GiB 的共享编译预留。冷启动至少相隔 2 秒，已经驻留的 worker 可以按剩余资源继续接单。

## CPU 与内存共享池

安装后可用 `C1_frax_pool` 运行 Fast 或 Refine A。也可在已配置的 Python 环境调用 `python -m C1_frax.memory_pool_batch`。共享池为每个冷启动 worker 分配 2.75 GiB 基础额度，默认启动间隔 2 秒。Refine 默认在可用内存低于 8 GiB 时暂停增发，回到 10 GiB 后恢复，新启动后至少留出 12 GiB。共享池按阶段发放和归还 CPU、内存额度，复用通过哈希核验的基础模型及带脚部凸包的碰撞模型。几何复检默认串行，`--audit-workers 2` 可在资源允许且全片至少 96 帧时借用辅助进程。结果、准入和回收分别记录在 `status.json` 和 `memory_events.jsonl`。

```sh
C1_frax_pool manifest.json outputs/pool-fast --mode fast
C1_frax_pool manifest.json outputs/pool-fast --mode fast --resume
C1_frax_pool manifest.json outputs/pool-refine --mode refine --repair-budget unlimited
```

共享池可接收在清单中标为 `smplx` 的输入，其人体准备参数与单条转换相同。续跑使用原清单、模式及选项，校验已经完成的产物，并对中断的 Refine A 项验证检查点身份及文件哈希。

批次 `accepted.json` 收录完全通过和带姿态备注通过的训练产物，逐条记录 `quality_status`、`pose_notes` 和文件哈希。共享池续跑时，可对经过产物校验的旧版带备注结果从原 `motion.npz` 补导训练文件。

## 续跑与诊断

批次使用原清单、原输出目录和原转换选项追加 `--resume`。共享池的批次记录是 `pool_batch.json`，普通调度的是 `batch.json`。续跑遵循原调度器的源码和产物校验。单条动作可用 `convert --continue-from` 从报告指定的检查点接续并写入新目录。`--recheck-from` 在兼容的代码更新后重新验收和生成候选队列。仍有残差的 V8 超时段可在续跑时重试。

批次状态为完成时，逐条查看 `frax/pipeline.md` 的「精修状态」。若报告提示该条动作的精修总预算耗尽且仍有任务，按原输入和转换选项用 `--continue-from` 接续该动作，并用 `--repair-budget` 指定下一轮新增的秒数。若报告只记录了单窗超时或候选拒收，先查看 `repair.json` 中对应的窗口和原因。 [单条续跑示例](../README.md#精修预算用完后续跑)
