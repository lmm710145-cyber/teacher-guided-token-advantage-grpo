# 在线训练预算与统计

预算由配置或 `--set` 指定，默认 null；不改变既有奖励、筛选规则、轨迹数和目标函数。

| 配置 | 计数与停止边界 |
|---|---|
| `max_sampled_trajectories` | 所有候选轨迹，包括拒收组；采样前按完整组检查，绝不为凑预算截断组 |
| `max_generated_tokens` | 所有候选输出 token；在完整采样 wave 之间检查，可超出至多一个 wave 的实际输出 |
| `max_teacher_tokens` | 教师打分的生成目标位置数；打分前检查，剩余额度不足整批就停止 |
| `max_training_seconds` | 采样、打分、更新阶段累计耗时；在 wave/阶段边界检查，可能超出一个在途 wave 或阶段 |

这些预算不包含 preflight、开发集评测、启动模型及 checkpoint 文件写入时间。
`training_seconds` 是已计量阶段耗时之和，不是作业总墙钟时间、GPU kernel 时间或 FLOPs。
教师计时是 scoring 耗时的子集，累计总时间只加一次。
完整批次在采样额度达到上限时仍可完成打分和更新；不足整批则不做部分 optimizer update。
教师额度不足或时间耗尽时，已产生但未用于更新的采样成本仍保留。

## 输出

- `batches/update-N/batch.json`：新增 `complete`、`budget_stop_reason` 和 `usage`。
  candidate/accepted/rejected groups、sampled/accepted trajectories、generated/accepted/discarded tokens
  都由实际轨迹汇总；OPD 单轨迹单元单列 `singleton_groups`，不计入 GRPO 零方差组。
- `budget.json`：带代码/数据/配置 fingerprint 的累计 ledger，按阶段保存事件及 totals。
  `teacher_target_tokens` 是被打分的输出位置；`teacher_input_tokens` 是对应未 padding 的完整前缀长度之和，
  包含分段重新计算。纯 GRPO 两项为 0。两项均不等同于教师 FLOPs。
- `metrics.jsonl`、`complete.json`：包含 `cumulative_usage`；effective_updates 只在 checkpoint 完整保存后递增。
- `budget_exhausted.json`：`complete=false`、停止原因、最后完成的步数和累计成本。
  该状态不表示全部 max_steps 已完成；环境故障和原有单批采集限制失败仍报告 failed。

## 续训

完整 checkpoint 的续训保留累计预算；复用已保存的采样批次不会重复计费。
若已完成打分但尚未更新，重新打分会作为新的成本事件累计。
采样输出已完整落盘或更新 checkpoint 已完整保存时，可以从对应产物恢复尚未提交的账目。

若进程在采样、打分或更新中途被杀，且没有完整成本记录，ledger 保留 pending。
系统拒绝假装该阶段成本为零而继续运行；应检查失败产物并以新 run 重启。
旧版本 checkpoint 缺少 ledger 时同样不补造历史成本，使用新 run；默认 fingerprint 机制仍禁止
在同一 run 中更换代码、数据和预算配置。累计停止后的 run 保留停止状态。

CPU 测试可验证计数、缓存重用、恢复与预算边界，不代表已运行真实 CUDA 训练。
