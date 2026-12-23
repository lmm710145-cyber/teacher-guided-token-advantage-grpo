# Qwen3 全参数训练与 Top-64 优势消融

这一目录保留 ALFWorld 与 WebShop 的实验实现。建议从仓库根目录调用 `prepare_ablation.py`，将历史输入与新的训练输出分开。仓库只提供代码与配置模板。复现实验需要另行准备对应的数据划分、环境资源和 SFT 权重。

## 方法

学生在线采样动作。每个生成位置的奖励等于教师给学生所采 token 的概率，落在教师前 64 个 token 之外时奖励为零。概率分母覆盖整个词表。用更新前学生策略下这一奖励的期望作基线，得到局部优势。轨迹优势来自每个任务内 8 条轨迹的终局奖励。当组内奖励相同时，轨迹优势为零，局部优势仍可生效。

两种优势加权后进入裁剪策略目标。独立的参考策略 KL 系数为 0.01，参考策略固定在学生 SFT 起点。权重顺序为局部、轨迹，取 (1, 0)、(0.75, 0.25)、(0.5, 0.5)、(0.25, 0.75)。原实验复用了已有的等权对照。新工作区可独立重跑四组。

| 环境 | 1.7B 学生 | 4B 教师 | RL 任务 | 每组轨迹 | 更新 | dev 任务 |
|---|---|---|---:|---:|---:|---:|
| ALFWorld | epoch 1 | epoch 2 | 757 | 6,056 | 190 | 135 |
| 随机化 WebShop | step 96 | step 96 | 2,311 | 18,488 | 578 | 413 |

任务顺序固定，每步最多 4 题，最后一步保留尾批。每完成 128 题及遍历结束后做全量 greedy dev，按成功率、平均奖励依次选取最佳模型。不同策略的生成长度和运行时长会变化。配置见 [alfworld.json](alfworld.json) 和 [webshop.json](webshop.json)。

## 运行条件

使用 Linux、Python 3.11、支持 BF16 的 NVIDIA GPU 和系统命令 `zstd`。原实验使用单张 32 GB GPU。启动前检查持久盘、内存及 `/dev/shm` 空间。训练、vLLM 生成和 CPU 环境桥使用独立解释器。

- [training-requirements.txt](training-requirements.txt) 记录训练环境。按本机 CUDA 版本匹配 PyTorch 和 bitsandbytes。
- 生成环境使用 vLLM 0.33.0、torch 2.14.0、transformers 5.17.0 和 tokenizers 0.23.3。
- [environment-requirements.txt](environment-requirements.txt) 记录环境依赖。单独安装 spaCy 的 en_core_web_lg 3.8.0 及 WebShop 所需 Java 运行环境。按目标平台重建解释器。

将输入归档解压到同一个目录。下例中的 `/srv/inputs` 应包含以下相对路径。

```text
autodl-export-20261207/resplit-80-10-10-sft30-rl70-seed42/{alfworld,webshop}/
agent-sft-full-20261208/assets/alfworld/
agent-sft-full-20261208/vendor/AgentGym-main/
agent-sft-full-20261208/runs/alfworld-Qwen3-1.7B/checkpoint-epoch-1/
agent-sft-full-20261208/runs/alfworld-Qwen3-4B/checkpoint-epoch-2/
agent-sft-full-20261208/search-more-20261219/student/retained/checkpoint-step-96/
agent-sft-full-20261208/search-teacher-plus2-20261219/start-step-96/
```

每个 SFT 目录需要模型、分词器和对应的 `evaluation.json`。准备脚本核对任务划分摘要、任务数和评测来源，记录模型分片摘要。工作区以符号链接引用数据和环境资源，训练期间请保留输入目录。

## 新建并验证一组实验

把示例中的解释器路径和输入目录换为实际路径。`--dest` 需要是尚未创建的新目录。将 `env_name` 改为 `alfworld` 可准备另一套任务。

```bash
set -euo pipefail
export TRAIN_PYTHON=/srv/train/bin/python VLLM_PYTHON=/srv/vllm/bin/python
export OMP_NUM_THREADS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_ALLOC_CONF=expandable_segments:True
export WEBSHOP_SEARCH_ORDER=shuffled WEBSHOP_SEARCH_SEED=42 WEBSHOP_SEARCH_EPOCH=0
env_name=webshop
queue=$("$TRAIN_PYTHON" full_parameter/prepare_ablation.py "$env_name" \
  --archive /srv/inputs --dest "/srv/experiments/$env_name" \
  --bench-python /srv/bench/bin/python)
echo "$queue"
CUDA_VISIBLE_DEVICES='' "$TRAIN_PYTHON" "$queue/validate.py"
CUDA_VISIBLE_DEVICES='' "$TRAIN_PYTHON" "$queue/check_flow.py"
```

`validate.py` 检查三组消融配置、优势和梯度，ALFWorld 还会实际执行环境重置与一步动作。`check_flow.py` 模拟采样和参数更新，检查训练、评测及恢复流程。这些检查不消耗正式训练预算。

确认验证成功后，在同一个 shell 内逐组训练。中断后可重新指定上面打印的 `queue` 路径、恢复环境变量并再次执行循环。恢复依赖原工作目录内的训练状态。

```bash
for job in token100-grpo000 token075-grpo025 token050-grpo050 token025-grpo075; do
  "$TRAIN_PYTHON" "$queue/train.py" --config "$queue/$job/config.json"
done
```

按组查看 `updates/`、`dev-tasks-*/`、`budget.json` 和 `finished.json`。WebShop 的差分保存和导出见 [archive.py](search-token64-ablation-20261221/archive.py)，还原时需要原始学生 SFT。优化器与随机状态置于作业的 `runtime/`，策略临时导出使用独立暂存目录。

## 代码索引

- [SFT](train.py)、[任务划分](splits/)、[完整遍历 GRPO](train_grpo_traversal.py)、[OPD](opd-20261214/)、[混合与局部优势](mixed8-20261216/)、[归一化对照](norm-webshop-20261218/)。
- [WebShop 搜索处理](webshop_search.py) 将商品编号、名称和价格一起置换，SFT 示范和在线环境共享排列规则。消融固定 seed 42、epoch 0。早期非随机实验需要单独核对原始配置。
- [ALFWorld 消融](alfworld-token64-ablation-20261223/)、[WebShop 消融](search-token64-ablation-20261221/) 和 [WebShop 恢复](search-token64-recovery-20261221/)。带日期的队列、诊断工具与说明对应历史实验，部分依赖原有路径、状态、配置或旧作业。新工作区按上文直接运行训练入口。
