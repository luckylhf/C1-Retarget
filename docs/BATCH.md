# 批处理与续跑

## 清单

批处理使用 JSON。每条记录包含唯一 `id`、`input`、`source` 和源文件的 SHA-256。输入路径可相对清单所在目录。共享池接受 BVH 和 SMPL-X，BVH 来源可填 `auto`、`lafan`、`soma` 或 `mocap`。普通调度接受 BVH。 [从目录生成清单并启动批次](../README.md#首次批处理)

SMPL-X 可填 `source: "smplx"`，权重目录和输入适配参数沿用单条转换用法。混合批中的 `--bvh-units` 和 `--bvh-translations` 只用于 BVH。`--input-fps`、`--up-axis`、`--units`、`--grounding` 和模型路径选项只用于 SMPL-X。同类选项在本批内共用。元数据缺失时按实际输入补齐，例如 `--input-fps 30 --up-axis y --units m`。需要不同命令行约定的输入应分批。含 LaFAN 或 SOMA 时使用 C1 的几何表，显式声明这些来源的记录会在派发前检查表的格式。 [输入与几何配置](INPUTS.md)

## 模式和预算

```sh
C1_frax batch manifest.json outputs/batch-refine  # 批量，默认精修，共享池，时间不限制
C1_frax batch manifest.json outputs/batch-preview --mode fast
C1_frax batch manifest.json outputs/batch-limited --budget 10m  # 整批限时 10 分钟
C1_frax batch manifest.json outputs/batch-limited --resume  # 本次时间不限制
```

`C1_frax batch` 默认使用共享池运行 Refine A，通过终验的动作自动导出 `training.npz`。Fast 默认从快速初解导出预览，结果统一标为 `review`。原来的 `C1_frax_pool` 命令改用 `C1_frax batch`，旧批次可以沿用原清单和输出目录续跑。

Fast 和 Refine 默认整批时间不限制。`--budget 10m` 和 `--budget 600` 都给本次命令 10 分钟，从命令启动起计，包含输入准备、资源等待、求解和终验。加 `--budget` 时沿用原先选择的调度器，普通 BVH 和 SMPL-X 批次继续使用共享池。到期停止派发和计算，留短时间关闭子进程和写报告。已验收且校验通过的训练文件保留在 `accepted.json`。

## 调度与资源选项

需要普通调度处理 BVH 时可用 `--scheduler managed`。单条 worker 时限 `--frax-timeout` 属于普通调度的高级选项，控制单个 worker 的运行时间。`--repair-budget` 控制单条动作的中段精修，Refine 默认不限时。设中段时限时，普通专项、A 的支撑相腿部与平台专项、跨脚重建分别受 20、40、90 秒的候选上限约束。中段耗尽后按已采用的轨迹完成时序收尾、限速补帧和终验。B、C 的 V8 单段时限单独计算。 [转换流程](PIPELINE.md)

`--segmented` 把已校验的 Frax 初解落盘后交给单独的精修进程。`--capacity-scheduler` 可按 CPU 和内存预算派发初解和精修任务。用 `C1_frax batch --help-all` 查看输入、资源配置和兼容参数。

普通调度默认以 2.75 GiB 常驻内存加逐帧估算作为冷启动下限，另有 2.75 GiB 的共享编译预留。冷启动至少相隔 2 秒，已经驻留的 worker 可以按剩余资源继续接单。

## CPU 与内存共享池

启动时打印实际选用的调度器、模式和整批总时限。Linux 上默认共享池批次在独立的 cgroup 内存限额 scope 内运行。冷启动 worker 获得一个 CPU 槽和 3 GiB 基础额度，默认启动间隔 2 秒。Fast 的默认主机保留量为 2 GiB。Refine 扣除已预留额度后，可用内存低于 8 GiB 时暂停增发，达到 10 GiB 且 cgroup 余量满足恢复条件后恢复，启动新 worker 后至少留出 12 GiB。CPU 槽、内存水位和 cgroup 余量共同限制实际并发。

共享池优先处理在跑 worker 的阶段申请，首次编译逐个放行。启动和阶段增量申请前重读内存，同时核对主机与 cgroup 的余量。已驻留内存已经反映在采样结果里，调度时再扣除每个 worker 已获额度中尚未使用的部分。放行前还检查按各条预计剩余峰值是否存在可完成的顺序，预计值用于准入，实际发放与归还另记。进程退出或阶段工作区释放后，额度可用于其他动作。

`status.json` 的 `running` 记录在跑阶段、CPU、等待原因与内存账本。`grant_bytes` 是当前额度，`resident_bytes` 是已驻留量，`unused_bytes` 是已获尚未用的部分，`forecast_peak_bytes` 是准入采用的预计峰值。`pending` 表示仍排队或需要接续的动作。`memory_events.jsonl` 记录额度发放、回收和准入拒绝，可区分 `startup_denied` 与 `grant_denied`。这些记录配合实际完成数和阶段推进用于排查内存等待。

Fast 可由空闲 worker 接续下一条动作，复用进程内模型和编译缓存。共享池复用经哈希校验的基础模型及带脚部凸包的碰撞模型，准备耗时和命中记录在 `model_cache.json`。几何复检默认串行，`--audit-workers 2` 可在资源允许且全片至少 96 帧时借用辅助进程，详细计时见对应 `attempt_*` 下的 `geometry_timings.jsonl`。

每条结果位于 `<id>/attempt_*/frax`，可用 `motion.npz` 回放。批次 `accepted.json` 收录精修完全通过或带姿态备注通过的训练产物，逐条记录 `quality_status`、`pose_notes` 和文件哈希。共享池续跑时，可对经过产物校验的旧版带备注结果从原 `motion.npz` 补导训练文件。

## 续跑与诊断

批次使用原清单和原输出目录追加 `--resume`。共享池从 `pool_batch.json` 恢复原模式和转换参数，包括 BVH 约定、精修预算及 SMPL-X 适配参数。显式给出不同的转换参数时，命令会在派发前报错。普通调度从 `batch.json` 和转换合同恢复已记录的参数。`--budget` 每次独立计时，续跑省略时本次不限时。

共享池保留校验通过的已完成结果，从可用的精修检查点接续，其余未完成动作重新求解。准备阶段到期时，`status.json` 标为 `phase: preparing`，本次不会启动 worker。到期状态为 `budget_exhausted`，用户中断状态为 `interrupted`。`unfinished` 可区分尚未派发、等待终验及等待导出的动作。已完成但待复核的动作记为 `review`。 [查看结果与排查](VALIDATION.md)

```sh
C1_frax batch manifest.json outputs/batch-limited --resume  # 本次时间不限制
```

单条动作可用 `convert --continue-from` 从报告指定的检查点接续并写入新目录。`--recheck-from` 在兼容的代码更新后重新验收和生成候选队列。仍有残差的 V8 超时段可在续跑时重试。

批次状态为完成时，逐条查看 `frax/pipeline.md` 的「精修状态」。若报告提示该条动作的精修总预算耗尽且仍有任务，按原输入和转换选项用 `--continue-from` 接续该动作，并用 `--repair-budget` 指定下一轮新增的秒数。若报告只记录了单窗超时或候选拒收，先查看 `repair.json` 中对应的窗口和原因。 [单条续跑示例](../README.md#精修预算用完后续跑)
