# ALFWorld Top-64 权重消融

每组从 Qwen3-1.7B ALFWorld SFT epoch 1 开始，KL 参考固定为同一学生起点，教师为 Qwen3-4B ALFWorld SFT epoch 2。沿用 mixed8-20261216/token64-alfworld-1.7B 的 0.5/0.5 对照，复用其采样与更新代码。当前 evaluate_fast.py 新增的搜索统计只在 WebShop 生效。

组名按 token 和轨迹的顺序记录权重。局部优势使用教师 Top-64 截断概率减去更新前的学生期望，不重新归一化。按种子 42 的同一顺序单遍覆盖 757 个任务，每题 8 条在线轨迹，包括所有奖励恒定组。每组 190 步，最后一步 1 题。每组采集 6056 条，生成 token 总数随策略变化。每组在完成 128、256、384、512、640、757 题后各做一次 135 题 greedy dev。保留最佳和最终模型。

launch.py 启动独立队列及磁盘保护进程。run_queue.py 等待 WebShop 队列释放锁并确认 GPU 空闲。运行状态见 status.json 及各组同名文件。比较结果写入 comparison.json，包含历史对照组。训练状态保存在各组 runtime，每 8 步及评测节点更新，训练完成保留模型并清理该组优化器状态。中断时确认原队列和训练进程已退出后可以重启 launch.py。validate.py 执行 CPU 梯度及真实环境检查。check_flow.py 通过模拟模型与采样验证中断、恢复和评测流程。
