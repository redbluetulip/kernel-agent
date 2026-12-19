# 第三方项目与实验来源

下列项目用于方法对照、任务来源、工具接入或提供公开参考。可通过项目链接取得相应版本。仓库不包含外部克隆、模型权重、认证材料或整套 GPU 评测环境。许可按本地记录列出，使用前请核对对应版本的上游条款。

| 项目 | 版本或身份 | 用途及许可说明 |
|---|---|---|
| [KernelAgent](https://github.com/meta-pytorch/KernelAgent/tree/e0647170da36ef9b059ac0bd3d60103aa4ed378b) | e064717 | R3 对照准备，Apache-2.0 |
| [KernelBench](https://github.com/ScalingIntelligence/KernelBench/tree/423217d9fda91e0c2d67e4a43bf62f96f6d104f1) | 423217d | 基准研究，MIT |
| [KernelMem](https://github.com/0satan0/KernelMem/tree/8b57ccc9adc2ae2f11fc487fd458a7ecc1ea014d) | 8b57ccc | 适配探索，未确认根许可证，未分发源码或补丁 |
| [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention/tree/cf9f520fcfef873534132e65e61e12d36b77ab62) | cf9f520 | GDN 公开参考，MIT |
| [Dogacel auto-gpu-kernel](https://github.com/Dogacel/auto-gpu-kernel/tree/db02153a64f0edf9d428f91a241d5cca2ddef9dd) | db02153 | DSA 公开参考，Apache-2.0 |
| [KDA](https://github.com/NVlabs/kda/tree/acdd79343c5e9d0c7cb96289f26fd3f1051ce785) | acdd793 | 使用本地 Codex 移植流程，代码 Apache-2.0，文档、技能及资源 CC BY 4.0 |
| [K-Search](https://github.com/caoshiyi/K-Search/tree/53c8fab9a5e8fab2c86610d24fbec5067f90e115) | 53c8fab | 原生搜索工作流与本机评测接入，Apache-2.0 |
| Atrex / AtrexBench | AtrexBench 快照 c4a5e00 | 早期系统对照，基准快照附 Apache-2.0 与 NOTICE，工作流版本及外部分发地址待核实 |
| [Codex](https://developers.openai.com/codex/) | 依批次而异 | 通用 Agent 客户端，模型标识见运行表，使用需另行获取服务 |
| [KernelWiki](https://github.com/mit-han-lab/KernelWiki)、[NCU Report Skill](https://github.com/mit-han-lab/ncu-report-skill)、[Humanize](https://github.com/PolyArch/humanize) | KDA 配套组件 | 仅说明实验环境，具体版本和使用条款见各上游 |

KernelBench-Hard 的外部轨迹、TopK 和 Paged GQA 的参照代码未分发。报告展示本机测量结果。GPU 环境还涉及 PyTorch、Triton、CUDA、Nsight Compute 以及任务特定组件。参考策略出处见 [选择设计](experiment-tools/shape_harness/docs/selection_research.md)。

研究者编写和集成的部分包括搜索控制、候选管理、隔离评测接口、并行规划、经验学习、实验与分析。经验条目和演化策略为实验产物。外部方法与基线归原作者所有。上游项目的许可不自动适用于本仓库。
