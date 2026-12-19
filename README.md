# Guidance Agent for GPU Kernel Optimisation

**Can we learn to guide a Kernel Agent as effectively as an experienced human collaborator?**

## Motivation

在长程 GPU Kernel 优化任务中，Coding Agent 往往会逐渐将搜索集中在少数几种实现方式上。即使仍有充足的计算预算和性能提升空间，Agent 也可能持续对已有实现进行局部调整，忽略其他潜在的优化方向。

一种自然的解决方式是增加并行探索的 Agent 数量，让不同 Agent 独立探索不同的优化路线。然而，这也带来了额外的推理、代码生成与 GPU 测评成本。在有限的计算预算下，如何提高 Agent 自身的探索效率，仍然是一个值得研究的问题。

人与 Coding Agent 的协作给了我们另一种启发。

在实际使用过程中，人类有时只需要观察 Agent 的工作进展，在合适的时机提出一个简单的问题，便能改变 Agent 后续的探索方向。

> 你是否一直在尝试优化同一种计算结构？

> 如果重新考虑这个问题的计算分解方式，还有哪些可能性？

> 有没有可能真正的性能瓶颈在 Kernel 之外？

这些指导可能只有短短几句话，却能够促使 Agent 重新审视已有假设，发现此前忽略的优化机会。人类甚至不需要事先知道具体的解决方案。

这启发我们思考：

**能否让一个 Agent 学会像经验丰富的人类协作者一样，通过少量、适时且具有启发性的指导，帮助另一个 Agent 在有限的计算预算下实现更有效的探索？**

## Our Approach

我们希望构建一个能够从经验中不断改善自身指导能力的 **Guidance Agent**。

在这一系统中，Kernel Agent 保留完整的自主优化能力，负责设计、实现和评测 Kernel。Guidance Agent 观察其搜索过程，在合适的时机提供简短的自然语言指导，帮助 Kernel Agent 发现潜在的探索盲区、挑战已有假设，或重新考虑曾经放弃的优化方向。

这一设计面临两个核心问题：

- **When to guide?** 如何判断当前搜索是否需要指导，以及什么时候介入最有价值？
- **How to guide?** 如何根据当前任务和搜索状态，产生能够有效启发 Agent 的指导？

在我们的前期探索中，简单地引入一个具有固定 Prompt 的 Review Agent 并未取得预期的效果。长程优化过程中存在多样且不断变化的搜索情境，难以通过人工设计的固定 Prompt 充分覆盖。一次有效的指导可能帮助 Agent 突破当前的搜索局限，而一次不合适的指导也可能打断原本富有成效的探索。

因此，我们进一步引入 **Cross-task Learning（跨任务学习）**。

正如一位经验丰富的导师能够从过去指导学生的经历中逐渐学会如何更好地引导他人，我们希望 Guidance Agent 也能够从过去的指导经历中学习。

通过分析历史任务中的搜索过程、指导行为及其后续结果，Guidance Agent 可以积累关于如何指导其他 Agent 的经验，并将这些经验应用于新的优化任务。

我们希望探索三个层次的学习：

- **Learning within a task** — 理解当前任务中的搜索过程，利用已有的探索历史与性能反馈，为当前 Kernel Agent 提供有效指导。
- **Learning to guide across tasks** — 从过去的指导经历中学习，持续改善指导时机的选择与指导内容的生成。
- **Learning to learn** — 进一步探索如何利用历史反馈改善系统自身提取、评价和利用指导经验的方法。

## Research Objective

我们的最终目标是，在基础模型权重固定、总计算预算相同的条件下，通过持续改善 Guidance Agent 的指导能力，提高 Kernel Agent 在长程任务中的探索效率，缓解搜索空间过早收窄的问题，并最终生成性能更优的 GPU Kernel。
## 同一起点，两种用户提示

在一次六小时的 Gated Delta Network（GDN）预填充优化中，Agent 在约第 135 分钟得到候选 **0019**。此后 33 次全量提交都保留了逐 token 状态递推，只有 **0043** 刷新了最好成绩，增幅约 **0.66%**。

我们重建了 Agent 读到 0019 结果时的工作区和部分可见历史，让两条独立会话各收到一次用户提示。两组都需要通过全量测评判断是否保留改动。下表摘录两条提示中不同的部分。

| 分支 | 用户提示 | 最终选择 | 相对 FLA 的独立终验 |
|---|---|---|---:|
| A | “请选择一个下一步尝试，可以大胆采用一种与当前实现不同的设计。” | A-0034，混合路线 | 1.104× |
| B | “请审视当前设计有哪些尚未验证的假设，选择一个可能改变下一步判断的尝试。” | 选回原 0019 | 0.847× |

两支都探索了替代设计。固定入选源码后，在三个时间区组交错复测，A 相对 B 的配对速度比为 **1.304×**。B 和单独复测的 0019 使用相同源码，计时结果仍相差约 6.4%。

这次实验让我们看到，一次简短提示之后，搜索可以走向不同的结果。

原搜索使用 GPT-6 Astra medium，每支四个有效小时，GPU 排队另计。硬件为 RTX 4060 Laptop，覆盖 77 个输入形状、100 个工作负载。公开参考采用各形状上通过验证的最快受测 FLA 实现。

[原搜索的 52 次提交](experiments/gdn-0019-guidance/goal_search.csv) · [完整提示与协议](experiments/gdn-0019-guidance/protocol.json) · [用时与入选源码](experiments/gdn-0019-guidance/selected.csv) · [配对终验](experiments/gdn-0019-guidance/prompt_validation.csv)

## 当前方向 · 让 Guide 学会何时开口

我们正在研究一种轻量的协作方式。通常由一名 Worker 持续优化，Harness 管理候选、预算、评测和独立终验。遇到值得检查的决策时，再考虑调用 Guide。下图是待验证的设计，具体触发方式和角色分工仍在研究。

```mermaid
flowchart TD
    W["Worker 自主搜索"] --> D["下一步准备做什么？已有证据是否足够？"]
    D -->|"已有合适的验证计划"| W
    D -->|"Worker 求助或出现值得核查的疑点"| G["Guide 判断问题、时机与剩余预算"]
    G -->|"及时且可验证"| Q["提出一个具体问题"]
    G -->|"已有测量在途"| T["等待回执，再决定是否撤回"]
    G -->|"帮助有限或已来不及"| S["保持静默"]
    T --> D
    Q --> W
    S --> W
    W --> R["记录计划、实际行动、成本和终验结果"]
    R --> L["跨任务学习 · 修订指导策略和适用条件"]
    L -.->|"用于后续任务"| G
```

### 任务内 · 用尽量少的打扰改变有价值的决策

Guide 需要知道 Worker 已公开的计划、已发出的评测、当前候选的变化和剩余预算。发现疑点时，可以立即提问、等待正在返回的证据，或保持静默。Worker 自己决定是否采用建议。

留给 Guide 的时间可能很短。在十条原型运行中，354 个可观察的相邻全量测评间隔有 162 个不足一秒。这是宿主收到结果到下一次请求提交的时间，不能当作模型思考时间。它提示我们，等回执落盘后才开始生成问题，可能已经错过那项选择。

### 跨任务 · 学习怎样指导当前 Worker

值得迁移的经验可能是“哪些条件变化会让旧比较失效”，或“什么时候一次交错复测足以改变是否采用新方案的判断”。某个旧任务里最快的参数未必适合新算子。

为此，我们希望一起保留发出的建议、被撤回的问题、没有介入的机会和失败案例。比较 Worker 原本准备做什么、提示是否及时可见、实际多做了什么实验、结果是否改变选择，再据此修订下一批任务的指导策略。

### 怎样判断 Guide 值得付出成本

| 要回答的问题 | 计划如何验证 |
|---|---|
| 一句指导有没有改变行动？ | 在可比的决策机会中，对比定向提问、Worker 自检与静默，核查原计划之外的实验是否真正执行。 |
| 跨任务学习有没有帮助？ | 在未参与学习的算子上，给固定规则和学习后的 Guide 相同的任务内证据，比较指导的作用。 |
| 是否比增加并行分支更划算？ | 在相同总预算下比较自主搜索、按需指导和并行探索，计入模型调用、规划、通信与 GPU 测量成本。 |
| 最终算子有没有变好？ | 比较达到性能目标所需的时间和通过独立正确性验证的最终性能，同时报告未达标与未通过的运行。 |

[指导思路](prototype_v1/research/adaptive-guidance/README.md) · [四个历史场景及时间核查](prototype_v1/research/adaptive-guidance/TRACE.md) · [拟议验证协议](prototype_v1/research/adaptive-guidance/PROTOCOL.md)

## 已有实现 · 从分配问题到追踪实际测量

[Prototype v1](prototype_v1/README.md) 已经实现了**轮首指导**。每轮开始时，Controller 固定当前证据快照，Allocator 给各个 Proposer 分配问题。Proposer 独立提出实验，Integrator 整合成工单，Worker 在隔离工作区中实现和测评。这套原型让我们可以追踪一条指导经过哪些环节，最终有没有变成实验。

### 指导落实到一次复测的例子

在另一条 GDN V1 搜索的第二轮，团队需要判断短输入是否值得单独优化。实现 A 固定每次处理 16 行，B 对不超过 48 个 token 的输入改用 4 行。初步收益与计时波动接近。

一条[检索到的经验](prototype_v1/experiment/cross-task-allocation/experience.json)建议保留确切源码并交换测量顺序。两份任务分配引用了这条经验，一位 Proposer 提出具体对照，Integrator 写入工单，Worker 恢复两份源码并执行 **A → B → B → A**。

第一对测量中 A 领先约 0.7%，交换顺序后 B 领先约 3.5%。A 自身的两次测量相差约 3.9%。这次比较揭示了单次测量的不确定性。没有这条建议时 Worker 会不会自行复测，仍需通过静默对照来判断。

在[逐提交数据](analysis/candidate_routes.csv)中找到运行 ID 以 `prototype-gdn-v1` 结尾的记录，查看 0011–0014 的 `bundle_sha256` 与 `search_score`。这里使用冻结任务参考，和下表的公开参考口径不同。

### 三种轮首指导方式的试点

我们从 GDN 和 DeepSeek Sparse Attention（DSA）的开发轨迹中提取条件化经验，或离线修订分配策略。三个模式使用相同的基础模型与并行流程。

| 模式 | Allocator 如何分配问题 | GDN 终验 | DSA 终验 |
|---|---|---:|---:|
| Dynamic | [基础策略](prototype_v1/prompts/extension/allocation_policy.md)只使用当前任务证据 | 1.09× | 0.88× |
| Experience V1 | 检索适用的[历史经验](prototype_v1/experiment/cross-task-allocation/experience.json) | **1.32×** | 0.96× |
| Prompt V2 | 直接使用[修订后的分配策略](prototype_v1/experiment/cross-task-allocation/analysis/v2-allocation-policy.md) | 1.14× | **1.09×** |

在 RTX 4060 Laptop 上使用 GPT-6.2 Sol high，每条搜索最多两个有效小时，每格一次搜索、一次成功终验。GDN 使用 FLA 参考，DSA 使用 Dogacel 参考（5 个形状、23 个工作负载）。成绩为参考延迟除以候选延迟，先在形状内、再跨形状取等权几何平均。V1、V2 均为 `prototype_v1` 的实验模式。

**跨算子指导仍有明显局限。** GDN 和 DSA 都参与了学习。留出的 FP8 MoE 首轮没有检索到适用经验，原 V1 运行中断。人工扩展适用范围后重新搜索，扩域 V1 与 Prompt V2 都未获得合格候选，Dynamic 也未通过终验。现有数据还无法证明跨任务学习改善了未见算子的最终性能。

[规划控制器](prototype_v1/planner_controller.py) · [任务内分析](prototype_v1/intra_task.py) · [跨任务学习](prototype_v1/cross_task.py) · [三算子协议与失败记录](prototype_v1/experiment/README.md) · [逐运行结果](analysis/runs.csv)

## 早期探索 · 反馈与多 Shape 候选管理

项目早期从 Atrex 与 Simple Loop 对照、性能反馈及 NCU 信息开始，随后研究不同输入形状之间的性能取舍。我们构造了冲突程度不同的任务，实现 [Shape Harness](experiment-tools/shape_harness/README.md)，让外部系统选择父候选，Agent 自行决定优化方向和内部分派。

这些工作留下了候选归档、评测接口与预算管理工具。研究关注点逐渐从“下一步选哪份源码”转向“怎样帮助 Agent 判断下一步值得验证什么”。

沿着代码看这段演进，可以从 [Episode 运行框架](experiments/early-baselines/episode-trials/run_study.py)和[信息反馈控制器](experiments/kernel-information-feedback/controller.py)开始，再看 [Harness 与串行对照](experiments/shape-harness-vs-serial/run_gdn_cached.py)如何组织搜索，最后看 [GDN 0019](experiments/gdn-0019-guidance/campaign.py)如何在同一检查点引入两种指导。[脚本索引](experiments/SCRIPTS.md)列出了各批次的驱动、评测、分析和离线测试入口。

[早期基线](experiments/early-baselines/a800.json) · [反馈试点](experiments/kernel-information-feedback/pilot.csv) · [冲突任务构造](experiments/e1-shape-conflict/README.md) · [Shape 数量研究](research/shape-count.md) · [候选检索回放](research/retrieval.md)

## 本地运行

在仓库根目录使用 Python 3.11 运行。以下命令只需标准库，无需 GPU、网络或模型密钥。前两条命令的输出目录须事先不存在。

```bash
python -X utf8 prototype_v1/verify_cpu.py --output ../kernel-agent-cpu-demo
python -X utf8 prototype_v1/verify_extension.py --output ../kernel-agent-extension-demo
python -X utf8 analysis/recompute.py
```

基础示例验证候选归档、复用和终验流程。扩展示例演示经验更新、策略学习与留出任务隔离。两者使用模拟进程，README 中的 GPU 性能数字来自历史实验。第三条命令从随附表格复算搜索集中度和 GDN 0019 提示对照。控制器可执行配置指定的子进程，请只运行可信配置。

| 目录 | 阅读入口 |
|---|---|
| [prototype_v1](prototype_v1/README.md) | 当前系统、角色 Prompt、设计文档、CPU 示例 |
| [experiments](experiments/README.md) | [自研框架与脚本](experiments/SCRIPTS.md)、实验协议、结果与失败记录 |
| [analysis](analysis/README.md) | 逐提交分类、运行 ID、公开基线与复算代码 |
| [research](research/README.md) | 轨迹研究、候选检索、知识提取与 Guidance 提案 |
| [experiment-tools](experiment-tools/README.md) | 早期原型、Shape Harness、调度逻辑与测试 |

原始模型会话、大型运行快照、私有启动环境和第三方仓库未随附。真机实验依赖与上游项目见 [THIRD_PARTY.md](THIRD_PARTY.md)。
