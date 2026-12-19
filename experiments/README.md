# 历史实验索引

按实验问题查阅。历史状态表只反映当时可见的材料，补做的独立终验另行登记。

**[按文件名查找自研框架与实验脚本](SCRIPTS.md)**。索引涵盖运行控制、评测、搜索、指导和结果复算，并列出可独立运行的 CPU 检查。

## 基线、优化轮次与中断

[A800 审计](early-baselines/a800.json) · [历史清单](early-baselines/inventory.csv)

远端 A800 实验在 GPT-6 Luna medium 上比较 Atrex fast 和 Simple Loop，30 个算子，每个条件各运行一次，计划三轮。重试批次替代断线的原批次。`trial_attempts` 计入失败，不等于成功计时。两种方法的轮次定义也有差异。

本机 RTX 4060 Laptop 上先做 fused_add_rms_norm 单算子长程实验，再考察三项任务、每项三个独立 Episode 内最好候选出现的位置。扩充任务的批次包含失败和部分记录。连续 30 Episode 方案最后可见状态仍在等待前置条件。外部 KernelBench-Hard TopK 轨迹只作方法参考。

`inventory.csv` 来自历史运行索引，选取了早期正式运行和开放系统对照的可公开字段。`campaign` 与 `run_id` 共同定位记录。状态含中断和旧快照，不据此统计当前正在运行的任务。

## 多 Shape、信息反馈与冲突

- **JustGoal** 固定评测中，Luna 与 Astra 两个 campaign 各完成 15 个正式会话。GDN 的单 Shape 专用解组合和三 Shape 实现按相同输入上的绝对延迟比较。[分析与限制](../research/shape-count.md)
- **反馈试点** GPT-6 Astra medium，GDN 两个单 Shape 与 DSA 一个单 Shape。每个会话最多两有效小时或 100 万非缓存输入加输出 token，先到为止。[共同提示](kernel-information-feedback/inputs/main-prompt.txt) · [9 个原条件和 3 个后加 raw NCU 条件](kernel-information-feedback/pilot.csv)。表中是各批次固定评测口径，每条件只取第一重复。部分搜索镜像不完整，尤其 DSA grouped_metrics 缺搜索目录，终验摘要仍在。
- **E1** 在 32 个等长合成 GDN Shape 上扫描 31 个发现候选，30 个取得完整计时，另有 8 个留出配置。[任务构造](e1-shape-conflict/README.md)通过候选池内验证。后续 Atrex 与通用 Agent 对照经历修复、重启，索引留有 3 条暂停快照，没有完整胜负结论。
- **并行探索的其他分支** R3 研究低保真反馈对候选排序和生成的不同作用，现有证据限于准备与 CPU Mock。KernelMem × AtrexBench 完成接口适配和预检，未确认正式模型优化结果。

## 搜索系统对照

[七条搜索配置](shape-harness-vs-serial/protocols.json) · [20 条运行的搜索与终验](../analysis/runs.csv)

- 两小时对照为 DSA、GDN 各一对。GDN 六小时对照加入聚合选父。`single_session` 持续使用同一会话，配置中的默认选父参数仅对 `parent_search` 生效。
- 我们适配了 Atrex、KDA 和 K-Search。归档的 DSA/GDN KDA 使用 GPT-6 Astra medium，DSA K-Search 使用 DeepSeek V4.1 Flash，均为两小时个案。KDA DSA 的早期驱动退出后补做了三次独立终验。模型与工作流存在差异，不能直接解释为单一算法的因果效果。
- [Prototype 批次](../prototype_v1/experiment/README.md)有 10 条轨迹，其中含中断的 MoE V1。TopK 与 Paged GQA 是另行接入的基准任务。

## GDN 引导与同期终验

[提示与配置](gdn-0019-guidance/protocol.json) · [实际用时与源码身份](gdn-0019-guidance/selected.csv) · [逐组终验](expert-baseline-comparison/seven-final/终验报告.md) · [1,638 条计时明细](expert-baseline-comparison/seven-final/workloads.csv)

六小时 GDN Codex Goal 搜索 的第 0019 次提交是事后选定的观察点。重建到读取该回执的边界，恢复候选和部分可见历史。两条新会话采用 GPT-6.1 Sol high，各 14,400 有效秒，GPU 串行，排队另计。原历史窗口剩约 13,505 秒，模型和上下文也不同。

A 选中 e000034，B 选回 e000019。终验按三个时间区组交错测量 A、B、0019、0043，正确性种子为 101、102、103。原始 0043 的历史终验为公开 FLA 的 0.785×，本批同期复测为 0.834×，不能混为同一测量。

同期报告还包括五个六小时 Goal/KDA 条件。Atrex 退出该批次。两组 MoE 没有合格候选，另五组入选源码与两个历史参照分别复测三轮。此批次独立于前述 20 条运行，避免将 A/B 或参照重测重复计入原始搜索数。
