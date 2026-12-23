# WebShop 搜索随机化

2026-12-19 起，本项目新增 WebShop SFT、RL、在线评测和离线评测默认采用页内商品顺序随机化。原始导出与已有实验保留原样。ALFWorld 不变。

- 默认模式为 WEBSHOP_SEARCH_ORDER=shuffled，WEBSHOP_SEARCH_SEED=42，WEBSHOP_SEARCH_EPOCH=0。原排序复现显式使用 WEBSHOP_SEARCH_ORDER=original。请为不同实验使用独立的输出目录。旧实验基准分数不能代替随机排序环境下的起点成绩。
- 搜索返回集合、分页、商品及按钮不变。按种子、轮次、任务 ID、页码、排序后的候选 ID 集合和商品 ID 的 SHA-256 排序，整体移动标题、价格和商品 ID。不使用目标 ID 或轨迹编号。组内相同页面、重复访问和不同算法的相同输入固定为同一顺序。
- 训练和离线 dev 通过 webshop_search.prepared(env,split) 读取缓存。原始数据的变换入口为 webshop_search.transform 或 common.dataset。默认已生成 prepared/search-v1-s42-e0。其他离线种子从项目根目录用 train 环境 python 运行 search-random-20261219/prepare_random.py 并设置上述环境变量。线上任务由 env_worker.py 在返回观察前统一处理，独立评测种子不需要重建训练缓存。
- SFT 使用基础 Qwen3-1.7B 和原始一轮训练日程，0/8/16/24/32 步分别在 391 条离线示范及 413 题在线 dev 上评测。按种子 42 成功率选择，平局看离线 NLL。教师固定为 Qwen3-4B 原 SFT epoch 3，顺序执行 42 至 46 五个搜索排列种子，teacher/aggregate.json 保存各轮完整结果、均值、样本标准差。策略均为 greedy。
- 旧代码备份在 original 目录。原版数据取自项目同级的 autodl-export-20261207，默认在线和预处理入口均已更新。历史备份中的独立脚本未改动。
