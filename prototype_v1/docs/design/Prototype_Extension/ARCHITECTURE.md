# 扩展架构与公共契约

> 历史设计和实现记录。本文涉及的真机环境与运行工件留在本地，公开示例见 Prototype 运行说明。

依据四份独立 RESEARCH 与各模块 DESIGN/SPEC；本文件先于正式实现。后续纠偏在实施记录注明。

## 共用执行链

`standalone.py → configure_planner → PlannerRun` 保持入口；新增 `extension.py` 负责可选扩展。原 `Execution`、Archive、Evaluator、CodexBackend、model_slot、RunLock 全部复用。扩展模型角色采用已有 calls/workspace/context.json、prompt.txt、result.json、trace、agent-result、settlement 布局。增加 role-specific validator，不替换已完成Planner/Worker。

轮首冻结Archive及最近任务内知识→allocator（动态模式）→独立Proposers→原Integrator→原Workers及评价归档→intra_analyzer（独立开关）→原子发布新知识→下一轮。独立终验仍由原finish完成，不将分析文字作为资格依据。

## 角色与可见性

| 角色 | 直接上下文 | 按需读取 | 可写结果 |
| --- | --- | --- | --- |
| allocator | task、名额、资源、knowledge、模式策略；仅V1检索经验 | 当前轮冻结Archive | slots分配，不派Worker |
| proposer | 原context + 本人assignment | 同轮冻结Archive/knowledge | 原proposals |
| integrator | proposal_batches、allocation结果、原context | 同轮冻结Archive | 原tasks |
| worker | 原工单、knowledge、任务契约 | 原授权Archive | 源码与搜索提交 |
| intra_analyzer | 旧knowledge、轮末evidence索引 | 截止已结算Worker的源码/回执/原始协议/Prompt | 可校验knowledge delta |
| experience_analyzer | 当前V1库、开发历史evidence_map | 物化开发证据包 | 经验delta或no_entry |
| prompt_optimizer | 当前Allocation policy、开发历史evidence_map | 物化开发证据包 | 新policy提案或no_change |

两个跨任务角色不在正常task搜索预算内隐式调用；显式`cross_task.py`接受独立config/budget，记录学习成本。完成任务后运行该入口、再启动下一任务，构成可重复闭环。正常V2仅加载发布policy，不加载V1库或源任务证据。正常V1固定基础policy，变化仅为库版本和检索结果。任务内分析在两版中相同且不看跨任务库。

## 模块所有权与接口

- 主Agent：`extension.py`、`learning_store.py`、`cross_task.py`、Controller/配置挂接与集成验收。
- Task A：`intra_task.py`；`new_knowledge(task_id,run_id,seed=None)`、`build_evidence_view(archive,workers,destination,*,task_id,run_id,round_id)`、`validate_delta(value,knowledge,evidence)`、`apply_delta(knowledge,delta,evidence)`。knowledge含schema/task_id/run_id/version/seed/entries/last_snapshot_id；evidence含root/index/evidence_ids/snapshot_id及身份。
- Task C：`experience_evolution.py`；`empty_library()`、`validate_delta(value,library,evidence_map)`、`apply_delta(library,delta,evidence_map)`、`retrieve(library,*,task_family,hardware,limit=8)`。库含schema_version/revision/entries/history；delta含status/update或no_entry、reason、operations。
- Task D：`prompt_evolution.py`；生成结果校验与配对接受纯函数，具体字段以该模块SPEC为准；不再建模型执行器。

跨任务`evidence_map`的key由宿主生成，value为`{task_id,group,split,round_id,kind,artifact,value}`。kind区分allocation/proposal/plan/dispatch/receipt/final/cost；原始值来自真实落盘文件。决策前快照与决策后结果分别记录，不给未执行方向虚构reward。

## 发布、隔离与恢复

`learning_store.py` 为 experience/prompt 两命名空间分别保存内容寻址不可变版本和HEAD。宿主持锁compare-and-swap parent，防止并发覆盖；同内容重复发布幂等，旧快照永不覆盖。version绑定payload、来源证据摘要、父版、成本、验证信息。

每个正常run启动时只读取一次所选namespace，内联保存`extension/snapshot.json`（学习版本/内容/固定Prompt hash）；之后不跟随HEAD。配置与snapshot均有指纹。恢复只消费原snapshot和已结算调用，轮末delta基版本与publication标记保证不会重复应用。只允许任务间显式换版。

正式留出使用显式learning_version及split=holdout；禁止该run作为学习来源。学习CLI要求manifest定义 task_id→{group,split}，开发和留出group不得重叠。未知来源拒绝；同时核对原run冻结split，不允许仅重贴manifest绕过。划分正确性依赖用户真实group标注，程序不能识别语义同源改名。

独立审查后的实施修订：扩展run的历史RUN#候选导入只允许同task_family、同split、同evidence_kind，并递归核验导入来源冻结快照；缺少冻结split的旧运行拒绝自动进入学习链。跨任务collector同样核验来源链，历史导入测量不重贴为当前任务outcome。直接源码包没有可自动判断的训练来源，其split适用性由实验清单负责人声明；不声称程序能识别手工复制的答案。学习输入与物化文件有hash清单，resume重新核验。

角色只挂载物化view，不挂载整个run/store。为防跨任务侧路，扩展模式拒绝额外agent.readable_roots；这不意味着可以对任意外部代码提供绝对安全保证。模型输出内容仅为数据，不能改变执行契约或评价命令。

## V2验证

每次optimizer只产生一个新policy。宿主先检查改动/引用/长度，然后用两个或更多显式开发任务配置（工程可允许一对用于最小单元测试）各自启动旧/新policy的新PlannerRun，同任务契约、相同预算和worker/evaluator配置，唯一区别policy正文。不能拿历史成绩替代父版重跑。保留各任务的独立终验、候选来源、用量与配对差异；接受阈值是工程默认，不构成统计结论。未验证或无改善候选留在学习run，不更新HEAD。

## 预算与权限

所有模型角色共用三个槽；新在线角色从搜索总预算扣除，轮首预留其阶段份额。模型排队不计有效时间，GPU/NCU/终验仍用原全局GPU锁。离线optimizer与配对rollout各自有显式预算，学习报告汇总其Token/有效秒/排队/GPU与终验成本；不报告后端未提供的金额。CPU fixture标明模拟，无真实模型或GPU实验授权扩张。
