# 串行多种子实验调度

`scripts/run_experiments.py` 负责派生配置、记录实验身份和串行启动；训练仍调用
`scripts/train_rl.py both`，保留真实预检、预算统计、checkpoint 恢复和评测流程。

准备 suite JSON，例如 `suite.local.json`：

```json
{
  "configs": {
    "grpo": "configs/alfworld_grpo.json",
    "opd": "configs/alfworld_opd.json",
    "hybrid": "configs/alfworld_hybrid.json",
    "tokenadv": "configs/alfworld_tokenadv.json"
  },
  "seeds": [42, 43, 44],
  "top_k": [32, 64],
  "token_lambda": [0, 0.5]
}
```

配置路径相对于仓库根目录，也接受绝对路径。先在各输入配置中设置真实模型、adapter、
数据和解释器路径。K/λ 网格只应用于 tokenadv，其他方法每种子运行一次；上述例子
共 21 个实验。省略网格时使用 tokenadv 配置自身的 K/λ。可只选部分方法。

```bash
python scripts/run_experiments.py --spec suite.local.json --output outputs/suite1 --dry-run
python scripts/run_experiments.py --spec suite.local.json --output outputs/suite1
```

`--dry-run` 校验输入并写出冻结计划和配置，不启动模型。它仍需要实际的数据文件和
adapter 权重才能计算现有训练 fingerprint。输出目录不得放入 `configs/`、`scripts/`
或 `training/`，以免生成文件反过来改变源码身份。

所有方法要求相同学生模型/起点 adapter、train/dev 路径、采样与评测设置、上下文/轮数
预算及更新/成本上限；使用教师的方法还要求相同教师模型/adapter。现有 fingerprint
进一步绑定实际数据、adapter 权重和运行代码。这里校验共享的冻结数据文件，并不重新
证明数据内部不存在泄漏，也不对基座大模型权重重新做全文件哈希。

各方法原有学习率、batch size、同奖励组过滤规则保持在派生配置中。因此共享上限不表示
实际计算成本相等；必须结合 B1 的累计成本和结果比较。λ=0 仍执行 tokenadv 的采样与
教师打分，不是纯 GRPO 的成本替代。不同种子是独立训练，不是重复 greedy 评测。

输出包括 `suite.json`、`configs/`、独立的 `runs/`、追加式 `logs/` 和 `status/`。
同一 suite 用文件锁避免重复启动；按固定方法/种子/网格顺序串行执行。
任一子进程失败或返回后没有合法 complete 标记即停止，预算耗尽也不会误标为成功。
重跑同一命令跳过配置一致且更新数匹配的已完成实验；未完成实验交给原训练入口续跑。
中断后若原训练入口发现无法安全恢复的预算事件，仍按其规则停止，不自动删账或重采样。
代码、输入文件、计划或生成配置变化会拒绝原目录，需另建 suite；运行过程中每个实验
启动前也重新检查 fingerprint。调度器不自动并行占用 GPU、不自动改预算，也不产出
效果结论。完整在线实验需在目标 CUDA/vLLM 环境执行。
