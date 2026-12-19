# 角色与提示词

| 阶段 | 正文 |
|---|---|
| P0 单规划 | [Single Planner](planner/Single_Planner.txt) |
| P1 提案与整合 | [Proposer](planner/Proposer.txt) · [Integrator](planner/Integrator.txt) |
| Worker | [固定段](worker_fixed.md) · [动态段](worker_dynamic.md) |
| 分配 | [输出契约](extension/allocation_contract.md) · [基础策略](extension/allocation_policy.md) · [固定多样化](extension/fixed_diverse.json) |
| 分析与学习 | [任务内分析](extension/intra_analyzer.md) · [经验分析](extension/experience_analyzer.md) · [Prompt 优化](extension/prompt_optimizer.md) |

外层三个小写 Planner Markdown 文件是早期占位模板。默认角色正文来自 `planner/`。Worker 模板还需结合 [worker_prompt.py](../worker_prompt.py) 和运行时工单阅读。
