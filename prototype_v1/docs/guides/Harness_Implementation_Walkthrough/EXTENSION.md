# 完整 Prototype 扩展的实际运行

> 历史设计和实现记录。本文涉及的真机环境与运行工件留在本地，公开示例见 Prototype 运行说明。

本页描述实际 `extension.py`、`cross_task.py` 和 Controller 接线；总计划记录文档先于实现的阶段。CPU记录只证明工程链，不证明真实模型/GPU优化效果。

## 配置与模式

仍使用 `standalone.py --config CONFIG --run-dir NEW_RUN`。原有planner配置可追加：

```json
{"extension": {
  "allocation_mode": "dynamic",
  "intra_task": true,
  "split": "development",
  "task_family": "gdn-family"
}}
```

| 模式 | planner.mode | extension.allocation_mode | 学习输入 |
| --- | --- | --- | --- |
| P0 | p0 | 缺省/original | 无 |
| P1 Original | p1 | 缺省/original | 无 |
| Fixed Diverse | p1 | fixed_diverse | 固定指令数组 |
| Dynamic | p1 | dynamic | 当前任务与知识 |
| V1 | p1 | experience | 固定policy+冻结外部经验 |
| V2 | p1 | prompt | 冻结演化policy，无经验检索 |

`intra_task`在各模式独立开关。V1/V2需`learning_store`路径，可指定`learning_version`发布SHA；省略时仅在新run启动读一次HEAD。空库支持开发冷启动。`split=holdout`必须明确learning_version。路径相对配置文件；拒绝额外agent.readable_roots，防止带外跨任务读取。

## 初始工作区、调用及实际输出

1. **启动。** 原configuration/execution之外，`extension/snapshot.json`冻结模式、split/family、所有扩展Prompt文本及学习payload/version，并有SHA。运行期间不跟随HEAD。P0/P1没有extension段时仍是原代码路径、原Prompt字节。
2. **轮首。** `planning/rXXXXXX/view/`保存原Archive源码/搜索回执、index、knowledge、worker-history。启用Analyzer时knowledge初始为schema/task_id/run_id/version=0/seed/entries；静态knowledge_file放seed。关闭时仍用旧静态JSON。
3. **分配。** Dynamic/V1/V2先启动`calls/allocator/workspace`。实际Prompt是[固定契约](../../../prompts/extension/allocation_contract.md)+[基础策略](../../../prompts/extension/allocation_policy.md)或发布V2正文。context直接给task/资源/slots/knowledge；完整Archive按需读。仅V1增加检索后的experiences及experience_version，不挂载全库。Fixed Diverse直接使用[固定数组](../../../prompts/extension/fixed_diverse.json)，没有额外模型调用。
4. **提案与派工。** allocator写result.json，经槽位/文本/引用校验保存allocation.json。每Proposer实际Prompt追加自己的assignment，context含allocation_assignment，不提供同伴输出。原Integrator收proposal_batches及allocation，仍返回原tasks。Worker仍通过instruction、knowledge和原Archive接口自主实现/测评。保留allocation slot→proposal_ids→task_id→submission_id链。分配失败结束该轮并终验已有合格候选，不伪装成功降级。
5. **轮末分析。** Worker全部结算后，`analysis-view/`物化公开Archive和本run已闭合Worker的实际Prompt、协议、search-events、notes，文件hash进入manifest。`calls/intra_analyzer`使用[实际Prompt](../../../prompts/extension/intra_analyzer.md)，直接context含旧knowledge和evidence描述，原件按需打开。模型输出create/update/retire，宿主核验task/run、base_version、revision和证据白名单。发布`extension/knowledge/vNNNNNN.json`，execution中的knowledge与analysis_done同次原子保存；无效/预算不足保留旧知识。下一轮才使用新版本。
6. **收尾。** 原finish集中选择本次合格源码、独立评价并交付。Analyzer不改资格、打分或终选，终验结果不会倒灌此前轮次。

每次角色调用沿用context.json、prompt.txt、WORKSPACE.md、output.raw.json、trace/protocol.jsonl、agent-result.json、settlement.json。材料可见不代表采纳；检查实际指令/提案/派工/代码链。CPU fixture确实将assignment传入工单并据测试标记选择假候选；该模拟逻辑只存在fixtures中。

## V1的跨任务闭环

学习需要显式独立预算和来源，不在任务结束后自动发起昂贵调用。先完成开发任务，再运行：

```powershell
python -B -X utf8 prototype_v1/cross_task.py --kind experience --config LEARNING_CONFIG.json --run-dir NEW_LEARNING_RUN --store LEARNING_STORE --source FINISHED_TASK_A --manifest SPLITS.json
```

LEARNING_CONFIG采用原Harness的合法task/agent/evaluator/budget/planner配置，其budget用于一次离线模型调用，不会执行其中的Worker搜索。SPLITS.json格式如下；同group不得同时进入两种split：

```json
{"tasks": {
  "task-a": {"group":"family-a", "split":"development"},
  "task-b": {"group":"family-b", "split":"development"},
  "task-held": {"group":"family-held", "split":"holdout"}
}}
```

宿主物化allocation/proposals/plan/dispatch/receipt/final/cost及原始轨迹索引。[experience_analyzer](../../../prompts/extension/experience_analyzer.md)读取冻结父库和evidence_map，给出add/revise/retire或no_entry。每操作必须有同任务决策与结果引用，证据强度仅observational/confounded，不生成虚构因果分数。

`learning_store.py`持publish.lock，比对父HEAD，先写`experience/versions/<sha>.json`再更新HEAD。条目稳定ID/revision，旧正文保留history；NO_ENTRY或无效输出不发布。后续V1启动冻结版本，每轮按task_family/hardware筛active条目，稳定按ID取前8，保存omitted_count。cue是否适用由allocator结合新状态判断；只投影过程文本，不给源码、历史artifact路径或全库。

最终实录见cpu-03的history→learn-v1→next-v1→revise-v1。更新HEAD后，next-v1仍保留首次加载版本。该目录同时包含V2接受和后续无改善拒绝两条完整配对路径。

## V2的文本生成、配对与发布

```powershell
python -B -X utf8 prototype_v1/cross_task.py --kind prompt --config LEARNING_CONFIG.json --run-dir NEW_PROMPT_RUN --store LEARNING_STORE --source FINISHED_TASK_A --manifest SPLITS.json --dev-config DEV_A.json --dev-config DEV_B.json
```

[prompt_optimizer](../../../prompts/extension/prompt_optimizer.md)根据真实反馈生成完整新policy、理由、风险、引用，或policy=null。正式代码没有预制多版本学习策略。固定allocation_contract、任务、评价器、其他角色Prompt均不演化。

每个dev-config建立`validation/pair-NNN/{baseline,challenger}`全新run；同任务、模型、预算和评价配置，只改policy。两侧均执行standalone CLI、多轮Worker和独立终验。首版配对从空起点开始，不提供额外initial/reference参数。比较键绑定配置和Worker模板，宿主核验实际冻结配置及真正加载policy；score取独立终验加权log加速比或负log延迟，历史搜索分数不能替代新rollout。

默认全部终验成功、平均差严格>0、每任务无退化才发布。`--min-mean-gain`与`--max-task-regression`可配置。没有dev-config时保存提案但不发布；无改善/退化/缺测保留旧HEAD。发布payload绑定challenger policy SHA。新任务V2只读`prompt/`下策略及当前任务，不检索experience。

`pairs.json`、`acceptance.json`、`learning-result.json`记录接受依据。provenance分列optimizer_cost与validation_costs，包含搜索/规划用量、搜索GPU、独立终验GPU及排队。后端未提供金额，不推算。接受仅是开发选版工程决策；fixture增量是模拟信号，不能称为科研收益。

## 隔离与恢复

- 只接受已结束且有final决策的开发来源，核验configuration与extension snapshot的split/family/hash/身份；CPU学习版本不能被live加载。
- 扩展RUN#历史候选导入仅允许同family/split/evidence_kind，并递归验证来源链；collector不把历史测量重贴成当前决策结果。旧来源缺冻结split时拒绝自动学习。普通源码包的真实来源仍需实验负责人声明，程序不能识别手工复制答案。
- holdout必须固定发布版本，其family不得属于该版本祖先训练/开发验证组；留出来源不能参与学习。task_id改名不等于任务族独立。
- `--resume`复用原快照和已结算调用，不重计费用或重复应用知识；learning-input和view文件hash重新核对。缺可信用量/未闭合Worker保持待恢复。
- 发布CAS冲突拒绝静默覆盖，保留候选供显式重新学习。真机部署未随附。
