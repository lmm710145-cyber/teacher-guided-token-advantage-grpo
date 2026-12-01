# Token advantage 诊断与消融

这些选项用于 `method=tokenadv`，通过 `scripts/train_rl.py --set KEY=VALUE` 设置。
默认目标保持 `A_group + λ(r-b)`，不改变原有采样和更新流程。

| 配置 | 默认值 | 行为 |
|---|---|---|
| `token_advantage_mode` | `centered` | `centered`: 局部信号为 `r-b`；`reward_only`: 去掉学生基线，使用 `r`；`trajectory_only`: 局部信号为 0 |
| `tokenadv_diagnostics` | `true` | 保存优势统计与 clipping 统计；设为 false 关闭这些汇总，保留基本训练指标和逐 token 信号 |
| `tokenadv_gradient_diagnostics` | `false` | 额外计算轨迹/局部信号的未裁剪梯度范数和余弦；增加计算与显存开销，可独立开关 |
| `token_lambda` | 配置文件原值 | 局部信号权重；0 表示在同一批轨迹上仅使用轨迹优势和既有参考 KL |

教师奖励、学生基线、局部优势和组合优势均在更新前冻结、停止梯度。
`reward_only` 中的局部信号不再满足原中心化信号的零期望性质。
`trajectory_only` 和 λ=0 仍执行教师打分，仍按 tokenadv 的规则保留零方差组；
它们用于同批目标消融，**不是纯 GRPO 的采样/成本对照**。纯 GRPO 的过滤规则不同。

## 执行示例

在模型、环境和数据配置完成后，各条件使用独立目录重新预检：

```bash
envs/train/bin/python scripts/train_rl.py both \
  --config configs/alfworld_tokenadv.json --run outputs/alfworld_centered \
  --set token_advantage_mode=centered

envs/train/bin/python scripts/train_rl.py both \
  --config configs/alfworld_tokenadv.json --run outputs/alfworld_reward_only \
  --set token_advantage_mode=reward_only

envs/train/bin/python scripts/train_rl.py both \
  --config configs/alfworld_tokenadv.json --run outputs/alfworld_trajectory_only \
  --set token_advantage_mode=trajectory_only

# 额外梯度诊断；另建目录，保留与普通实验分开的时间预算记录。
envs/train/bin/python scripts/train_rl.py both \
  --config configs/alfworld_tokenadv.json --run outputs/alfworld_gradient_diag \
  --set tokenadv_gradient_diagnostics=true
```

各模式和开关进入现有配置/fingerprint 校验，不能在旧 run 中直接切换。模式之间
保持相同 seed、初始化、数据与预算，在线策略更新后采样轨迹仍可能分叉；代码不声称
不同运行得到同一批轨迹。以上是实验入口示例，不是已运行的实验结果。

## 输出与分母

每批 `batches/update-N/token_advantages.pt` 保存 reward、baseline、local、combined
和 teacher top-K mass/hit，关闭汇总时也保留，用于检查冻结的实际训练信号。
启用汇总时另写 `advantage_diagnostics.json`，更新后写 `update.json` 并汇入
`metrics.jsonl`。

- 优势汇总按所有实际生成 token 等权平均（`diagnostic_weighting=generated_token_mean`），
  不按切分片段平均。包括 top-K 命中率、保留概率质量、轨迹/局部/加权局部/组合 RMS。
- `raw_centered_local_rms` 始终统计原始 `r-b`，便于与移除基线/局部信号的模式比较。
  `weighted_local_to_trajectory_rms` 在轨迹 RMS 为 0 时为 `null`。
- `trajectory_local_sign_conflict_fraction` 以全部 token 为分母；
  `nonzero_signal_sign_conflict_rate` 仅以两个信号都非零的 token 为分母。
  `nonzero_trajectory_sign_flip_rate` 统计组合优势相对非零轨迹优势的符号翻转。
  条件分母为空时报告 `null`。
- `ratio_outside_clip_fraction` 是 ratio 超出 `[1-ε, 1+ε]` 的比例，与原 `clip_fraction`
  相同；`active_policy_clip_fraction` 仅统计 PPO min 实际选择裁剪分支的比例：
  正优势且 ratio 高于上界，或负优势且低于下界，零优势不计。二者均沿用损失的
  权重：轨迹等权、轨迹内 token 等权，而非上述全体 token 等权。
- 额外梯度诊断是**未裁剪、未加参考 KL**的两个分量，不能当作真实组合 PPO 梯度的
  可加分解。诊断通过 `autograd.grad` 读取梯度，实际更新仍对组合目标执行一次 backward。
  诊断耗时包含在更新用时/训练预算中。

当前每批只更新一次且先校验行为概率，因此 clipping 比例可能接近零；它是检查值，
不应被解读为优势方法效果更好。CPU 测试验证开关诊断后实际优化器参数更新一致，
完整 CUDA/vLLM 实验仍需在目标环境运行预检。
