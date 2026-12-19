# Shape Harness v0.1

> 在 experiment-tools 目录运行 python -m shape_harness demo --output ../../shape-demo 体验合成搜索。下文节选算法设计，实际搜索结果见仓库根目录。

## 系统边界

```
外部控制器：初始实现 → 全量测评 → 候选档案与活跃池 → 选择父候选
                                                    ↓
Codex：父候选源码 + 全部 Shape 性能 + 完整 workload 目标
       自主分析、修改、调试、决定分组与内部 dispatch
                                                    ↓
工作区 evaluate.py → 文件 IPC → 预算登记 → 源码快照 → 全局 GPU 锁
                                                    ↓
完整正确性与性能结果 → 候选晋升/保留 → 下一轮
```

控制器没有 `target_shape` 决策，也不强制 Agent 本轮优先哪种 Shape。显式冲突矩阵、动态分组、NCU 工具及在线学习优化潜力均不在第一版内。

每个优化调用使用独立工作区和一个新的 Codex thread。代码起点由 Harness 选择，Agent 获得完整逐 Shape 表；第一版不继承父候选的整段自然语言对话，以免不同谱系的上下文长度成为隐藏处理差异。调用内部可多次测评/修改，受同一全量测评通道与调用预算约束。这是当前实现选择，可在后续专门比较持续 session，但不影响既有冻结批次的会话规定。

## 候选与选择算法

每个候选是一个覆盖全部 Shape 的完整实现，可以内部 dispatch。所有正确、完整实测过的源码包永久保留；活跃池只控制下一轮可选父代。相同源码包不会成为多张选择票，重复测评依然计费并保留证据。

默认 `shape_softmax`：令 `u[c,s] = -log(t[c,s])`，逐 Shape 在候选间做 softmax，再按固定 Shape 权重加权，并混入均匀探索：

```
P(c) = (1-epsilon) * sum_s w[s] * softmax_c(u[c,s]/temperature)
       + epsilon / number_of_active_candidates
```

默认 `temperature=0.25`、`epsilon=0.1`、活跃池容量 8，均为工程初值，**没有经过算法效果调参或验证**。逐 Shape 的参考时间在该归一化中相消；绝对快慢量级不同的 Shape 不会仅因为单位尺度大而支配选票。

活跃池保留整体最佳和强互补实现，并为尚未覆盖的初始谱系预留部分容量，再按性能包络的边际改善填充。`family_id` 表示初始来源/谱系，不是假定已经识别了计算结构。当前被支配的不同起点仍可获得有限探索机会；容量不足时不可能保证每个谱系都留下。

可替换策略：

| policy | 行为 |
|---|---|
| `shape_softmax` | 逐 Shape softmax 投票 + epsilon 探索 |
| `aggregate_best` | 选择当前整体分数最高的候选 |
| `uniform` | 活跃池内均匀随机选择 |
| `gepa_frontier` | 按各 Shape 最优候选出现次数加权抽样 |

所有策略复用同一活跃池和 Agent 提示，适合隔离父候选选择机制。`aggregate_best` 是共享该框架的贪心选择对照，不宣称完整复现自由持续会话的 Simple Loop。`gepa_frontier` 是借鉴 GEPA 的选择基线，不包含原算法的全部反思、接受门槛和 merge。

算法来源与设计边界见 [selection_research.md](docs/selection_research.md)。性能向量投票本身不代表科学新颖性已经确立。
