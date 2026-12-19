# Prototype 实验

[跨任务批次驱动](cross-task-allocation/run.py) · [开发任务对照](cross-task-allocation/development_comparisons.py) · [报告生成](cross-task-allocation/report.py) · [TopK 驱动](ada-topk/run.py) · [Paged GQA 驱动](ada-paged/run.py)

这些脚本记录原有真机工作流，依赖未分发的启动器、冻结输入与 GPU 环境。公开版的离线演示见 [Prototype README](../README.md)，其他批次见[脚本索引](../../experiments/SCRIPTS.md)。

## 并行搜索与经验演化

[冻结设置摘录](cross-task-allocation/protocol.json) · [V1 条件化经验](cross-task-allocation/experience.json) · [V2 分配策略](cross-task-allocation/analysis/v2-allocation-policy.md) · [完整分数与状态](../../analysis/runs.csv)

筛选运行 ID 中含有 `-prototype-` 的记录。模型为 GPT-6.2 Sol high，每条正式搜索最多两个有效小时，从空候选开始。每轮两个 Proposer，至多两个 Worker。GPU 测评、NCU 和终验串行，模型与 GPU 排队单计。每条成功搜索按原协议独立终验一次。

1. 先在 GDN、DSA、MoE 运行 P1 + Dynamic + Intra。前两者为开发任务，MoE 为留出任务。
2. 从 GDN、DSA 的开发历史分别生成条件化分配经验和分配策略 Prompt，冻结后用于后续任务。MoE 没有回流学习。
3. GDN、DSA 的 V1 和 V2 属于补跑。DSA V1 使用原选中源码和原种子重试终验后通过。
4. MoE Dynamic 的 32 次全量提交中仅一次取得完整搜索分，终验失败。V1 原版首轮检索为零，11 次提交后中断。人工将 MoE 加入三个条目的适用范围，另起一次从零搜索，7 次提交均未产生合格候选。V2 的 14 次全量提交均未通过完整正确性检查。

归档共 10 条轨迹，包含中断的原 V1。扩域 V1 与原 V1 分列。没有可用于证明跨任务性能收益的 MoE 终验分数。

## 新任务接入

[五 Shape FP32 TopK](ada-topk/README.md) · [五 Shape Paged GQA Decode](ada-paged/README.md)

两题都经过基线和评测工作流检查。TopK 暴露次正规数的编译选项问题，Paged GQA 显示预热与预规划会影响计时。档案未包含这两题的正式 Agent 搜索轨迹。
