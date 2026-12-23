# WebShop Top-64 优势权重消融

三个作业名依次标明 token 权重和轨迹权重的百分数。串行队列 run_queue.py 等待 search-token64-recovery-20261221 释放 GPU。三组都从独立加载的 1.7B 随机化 SFT 第 96 步开始，KL 参考固定同起点，教师为 4B SFT 第 96 步的独立备份。

每组的 2,311 道任务均按 task-order.json 顺序在线采样，每题 8 条，包含奖励恒定的组。任务和采样种子相同，策略更新后实际轨迹及生成 token 数可能不同。前 577 步各 4 题，第 578 步 3 题。每组有 19 次训练后完整 dev 评测。共同基线来自 SFT checkpoint 的 evaluation.json。按 dev 成功率、再按平均奖励选 best，final 单独保留。budget.json 记录实际生成 token 等预算，comparison.json 汇总已完成组。

参考组 0.5/0.5 曾被中断，应取 search-distill-20261220/token64 的 step 1 到 384 与 search-token64-recovery-20261221/token64 的 step 385 到 578 拼接。恢复时重建了优化器状态，中断前的 385 至 498 步不要重复计入有效训练路径。该组不属于本次三个独立作业。

此版本在每组的 runtime 目录持久化优化器及 RNG。原实验有部分任务曾用内存盘，重启后需要从已验证的差分恢复。每次 dev 后相对学生 SFT 进行无损权重差分保存，保留 best、latest、final。请保留原始学生权重。archive.py 可从差分导出完整 Hugging Face checkpoint 至不存在的目录，自动校验还原后的 SHA-256。若 best 指向 SFT 基线，直接使用该基线。持久磁盘空间不足时，快照暂存 /tmp 内存盘并通过链接指向该位置，重启前应检查实际路径和备份。

在当前目录导出一个模型的示例

```sh
python archive.py token100-grpo000/best /tmp/token100-best-hf
```
