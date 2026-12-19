# 父候选选择与活跃池：v1 设计依据

实现文件：`selection.py`；测试：`test_selection.py`。

本模块只选择父候选，Agent 始终接收完整 workload 目标与所选候选的逐 Shape 性能。模块不指定 target Shape，不进行 Shape 聚类，不使用冲突矩阵，不运行模型或 GPU。

## 1. 本轮检索与结论边界

通过 agent-reach 的 Exa 后端进行两次定向检索：

1. `site:gepa-ai.github.io/gepa/guides/candidate-selection per key frontier proportional count selection`
2. `algorithm portfolio greedy per instance performance complementarity Hydra algorithm configuration portfolio`

核对的是返回的官方文档与原始论文摘录；本轮未克隆 GEPA、未冻结上游 commit、未全文复现 Hydra，也未进行系统性新颖性调查。

- [GEPA Candidate Selection Strategies](https://gepa-ai.github.io/gepa/guides/candidate-selection/)：为每个 key 维护达到最佳分数的候选；按候选出现在多少个 key 的最优集合中加权抽样。每个 key 可为实例或目标。这是 per-key champion 集合，可能遗漏从不单项第一的均衡非支配候选，不能称为完整数学 Pareto 前沿。
- [Hydra 原论文](https://ojs.aaai.org/index.php/AAAI/article/download/7565/7426)：选择新配置时关注其相对已有 portfolio 的实例级边际改善；原文使用新候选与已有组合表现逐实例取较优值的目标。它为“按现有组合包络的额外贡献保留互补候选”提供先例。本实现没有复现其配置器或实例选择器。

因此，“逐实例性能参与选择”和“保留互补实现”本身已有先例。当前实现的作用是提供清晰、可消融、可回放的 Kernel 搜索机制；不能据此声称算法新颖或优于 GEPA。

## 2. 数据与目标

输入候选为：

```python
{
    "id": "candidate-0003",
    "latencies_us": {"small": 3.1, "large": 28.0},
    "family_id": "seed-0001",
    "created_index": 3,
}
```

候选必须已经通过外部冻结 evaluator 的完整正确性检查，具有精确匹配的 Shape 集，计时为正有限值。外层按完整源码包哈希去重；相同代码的重复测量不能当作多个投票候选。`family_id` 代表初始化谱系，通常由后代继承；它不是已经验证的计算结构分类。

所有 Shape 权重为正且合计 1。参考延迟对候选排序是常数，故使用 `L(c) = sum_s w[s] * log(t[c,s])`，较小为佳。它与冻结 reference 下最大化加速比几何平均等价，不能替换为算术平均延迟后仍声称目标相同。

## 3. 父候选策略

| 策略名 | 行为 | 边界 |
|---|---|---|
| `shape_softmax` | 每个 Shape 对候选分配平滑票数，按 Shape 权重合并，再混入均匀探索 | 默认候选策略；不估计后代的真实改进潜力 |
| `aggregate_best` | 只选择当前 `L(c)` 最小的候选 | 贪心对照；不额外加探索噪声 |
| `uniform` | 在当前活跃池上均匀选择 | 检验有信息选择是否优于单纯多起点探索 |
| `gepa_frontier` | 每个 Shape 的精确最优候选各获得该 Shape 权重的完整票数，再全局归一化 | GEPA-style 父代选择适配；不是 GEPA 系统复现 |

默认 `shape_softmax`：

```
q(c | s) = exp(-log(t[c,s]) / temperature)
           / sum_k exp(-log(t[k,s]) / temperature)
P(c) = (1 - epsilon) * sum_s w[s] * q(c | s) + epsilon / pool_size
```

默认 `temperature=0.25`、`epsilon=0.1`。前者让延迟 2 倍的差异对应约 16:1 的单 Shape 原始票数比；后者让每个活跃候选至少有 `0.1 / pool_size` 的概率。这些是透明的工程起点，尚未校准，也没有统计最优性主张。正式研究需预先冻结或仅在独立 pilot 上调参。

实现先减去各 Shape 的最快 log latency，再计算指数，因此不会因极快/极慢候选而指数上溢。逐 Shape 单位分别变化不会改变选择概率。温度趋小时接近逐 Shape 最优投票，但有多个精确并列者时，softmax 的分票方式与 `gepa_frontier` 的完整 key 票数并不完全等价。

`gepa_frontier` 的并列者均取得完整 key 票数，再整体归一化，符合“按 key 出现次数”解释。它采用精确计时相等，尚未引入未经标定的噪声容差。`aggregate_best` 的总分并列按 `created_index`、`id` 稳定打破。

`temperature` 和 `epsilon` 仅影响 `shape_softmax`。其余策略保持各自定义，不因统一函数签名而悄悄混入随机探索；参数仍统一验证并在选择元数据中标明 `used_by_policy`。

## 4. 有容量上限的活跃池

完整候选档案由外层永久保存；活跃池仅决定当前可以选择的父候选。`active_pool` 是确定性保留启发式：

1. 必须保留整体分数最好的候选，包括从未在单个 Shape 第一的均衡实现。
2. 若仍有空间，保留相对当前逐 Shape 最快包络具有最大正边际改善的一个候选。
3. 在剩余 `r` 个槽中，为尚未覆盖的初始谱系预留 `max(1, r // 3)` 个槽，实际数量受剩余槽数和未覆盖谱系数约束。每次选择未覆盖谱系中整体分数最好的代表。
4. 其余槽按加权 log 延迟包络的边际改善填充；如果所有边际改善为零，优先补充尚未覆盖的谱系，再按整体分数填充。

所有选择始终受 `capacity` 硬上限约束。`capacity=1` 退化为整体最佳；池容量已足以容纳所有候选时直接全部保留。初始谱系预留允许一个目前被所有主流候选支配的实现保有探索机会，符合“不同起点可能有不同后代”的待验证假设。

代价也明确：谱系预留可能挤掉一个能改善包络的候选；当谱系数量超过池容量时不保证每个谱系都留下；性能较差的某些谱系仍会被排除。当前规则不使用该谱系过去获分配的次数，不能宣称长期公平探索。父候选分布中的 epsilon 只覆盖活跃池，不覆盖整个历史档案。

边际包络用于保留候选，不是最终可提交程序的实测分数。任何组合/dispatch 后的实现都仍需实际测评。对所有选择策略使用同一活跃池规则，才能先隔离选择概率本身的作用；如要评估候选保留的价值，需单独改变保留规则做消融。

## 5. 可审计接口

```python
active_pool(candidates, shape_ids, weights, capacity) -> list[str]
selection_probabilities(candidates, shape_ids, weights,
                        policy="shape_softmax", temperature=0.25, epsilon=0.1) -> dict[str, float]
select_parent(candidates, shape_ids, weights,
              policy="shape_softmax", temperature=0.25, epsilon=0.1,
              rng=random.Random(...)) -> dict
```

返回的选择包括 `parent_id`、所有候选的 `probabilities`、`random_draw`、策略名和参数；无 target 字段。调用方负责保存 RNG 状态、活跃池成员、不可变候选计时证据及配置，以支持断点恢复和审计。内部按创建索引与 ID 固定候选顺序，外层字典/列表顺序变化不会改变抽样。

空候选池的 `active_pool` 返回空列表，选择接口拒绝空池。输入缺失 Shape、非正/NaN/Inf 计时、重复 ID、无效谱系或未归一化权重均拒绝，不能悄悄把缺测当成快速候选。
