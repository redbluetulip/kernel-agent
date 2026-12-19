# 执行流程与调用链

> 历史设计和实现记录。本文涉及的真机环境与运行工件留在本地，公开示例见 Prototype 运行说明。

## 整体流程

```mermaid
flowchart TD
    A["读取配置与启动参数"] --> B{"planner 模式"}
    B -->|无 planner| C["Execution 初始化，运行一个 Worker"]
    C --> D{"episode-only"}
    D -->|是| E["关闭桥接，保留搜索回执"]
    D -->|否| X["选择已测快照，独立复测"]
    B -->|P0 或 P1| F["PlannerRun.prepare：Archive、配置、账本"]
    F --> G{"轮数与资源允许"}
    G -->|是| H["begin_round：冻结源码、回执、知识、Worker 历史"]
    H --> I{"P0 或 P1"}
    I -->|P0| J["Single Planner 写 result.json"]
    I -->|P1| K["独立 Proposers 各写 result.json"]
    K --> L["Controller 校验，Integrator 读取 proposal_batches"]
    L --> M["Integrator 写 result.json"]
    J --> N["校验最终工单并写 plan.json"]
    M --> N
    N --> O{"工单与资源"}
    O -->|有工单与资源| P["每批最多 3 Worker，各自复制轮首档案"]
    P --> Q["Worker 编辑，调用 evaluate 或诊断，读取回执并迭代"]
    Q --> R["关闭桥接，结算，合并当前 Worker 的搜索证据"]
    R -->|还有工单与额度| P
    R --> S["写 dispatch.json，结束该轮"]
    O -->|有工单但额度用尽| S
    O -->|空计划或规划失败| T["finish：收集本次合格候选"]
    S --> G
    G -->|到轮数或资源上限| T
    T --> X
    X --> Y["通过后交付，记录终验结果与停因"]
```

搜索内的回路在 Worker 的单个 Codex turn 内发生。跨轮回路由 Controller 执行，每次规划、每项 Worker 都启动新的会话。独立复测只评估已选源码，若无合格候选直接落盘 `no_qualified_candidate`。 [Planner 循环](../../../planner_controller.py) · [Worker 生命周期](../../../standalone.py) · [终验](../../../standalone.py)

## 1. 启动与初始状态

**入口与模式。** `standalone.py main` 读取 `--config` 和 `--run-dir`，可传 `--initial`、多个 `--reference` 和 `--instruction`。有 `planner` 配置时，经 `configure_planner` 归一化再进入 `PlannerRun.run`。无该配置时进入同一个 `Execution`，默认终验；`--episode-only` 只用于这条单 Episode 路径。P0 是单规划 Agent 对照。P1 需要至少两个 Proposer。默认配置为两名 Proposer、每轮至多两个 Worker、最多一轮。真机部署未随附。 [参数与分流](../../../standalone.py) · [Planner 配置](../../../planner.py)

**GDN 任务如何进入。** `gdn.py public_task` 从原批次冻结任务读取 77 个 Shape 和 100 个 workload UUID，补公开算子描述、函数签名、正确性公差和规格。配置分为 `task`、`budget`、`agent`、`evaluator`、`evidence_kind`，以及可选 `planner`、`worker`。Fixture 用 `fake_codex.py` 和 `fake_gpu.py`。实机配置使用 prepared evaluator，复用冻结参考延迟、旧批次 seeds 和 profile 配置。预算同时包含非缓存 Token、累计有效秒数和端到端墙钟秒数，可选搜索 GPU 秒数。 完整 CPU 任务 · [配置构造](../../../gdn.py) · [配置校验](../../../standalone.py)

**Controller 初始化。** `PlannerRun.prepare` 持 `controller.lock`，首次要求新目录，创建根 Archive 和 `p-…` 执行账本，写 `configuration.json`、`execution.json`。指纹绑定配置及启动选项，另存 Worker 模板路径和哈希。直接给源码包时只捕获精确源码。给 `RUN_DIR#CANDIDATE_ID` 时，要求源执行已结束并核对源码哈希，只导入指定候选的搜索历史、公开诊断及可用报告。没有初始源码时 Controller 的 `initial` 为 null，空实现留到各 Worker 初始化。 [初始化及导入](../../../planner_controller.py) · [Archive 导入](../../../archive_store.py)

## 2. 冻结轮首，规划并派发

1. `begin_round` 从根 Archive 复制累计搜索回执、诊断和已归档源码，生成 `planning/rXXXXXX/view`。索引同时以 `c-…` 源码、`s-…` 提交和 `e-…` 测评 ID 寻址。初始上下文与知识由配置文件加载，未提供时均为空对象。快照 SHA 取索引、公开回执和知识，轮次编号、资源和 Worker 账本在快照散列之外。 [冻结视图](../../../planner_controller.py)
2. 每个规划调用在自己的 `calls/<slot>/workspace` 启动。Controller 写 `context.json`、指引和宿主 Prompt；Codex 只收到文本，按需读文件。P0 直接调用 `single_planner`。P1 将 Proposers 按最多三个并行，每个都读取同一轮首输入。Controller 收齐可结算结果和用量后，生成 `proposal_batches` 给 Integrator，同一 view 配上更新后的剩余资源。Integrator 可以采纳、组合、改写、拆分或自拟。 [准备与发送](../../../planner_controller.py) · [P1 汇合](../../../planner_controller.py)
3. 所有角色通过 `workspace/result.json` 交接。校验包含文件类型与大小、角色允许字段、ID 可见性，以及最终工单数上限。非完成调用的 JSON 不参与调度；失败 Proposer 的状态和错误仍进批次账本，有效同伴仍可用。最终空列表需要理由并结束搜索，最终无效/非完成计划也结束搜索。Controller 没有开启修复 Prompt 的回路。 [原件归档及校验](../../../planner.py) · [结算](../../../planner_controller.py)
4. `advance` 写 `plan.json`，按计划顺序赋予 `rXXXXXX-tXXX`。工单含 `instruction`、`base_id`、`reference_ids` 和可适用的 `proposal_ids`。Controller 根据轮首索引将 ID 别名解析为源码 ID，参考去重，过滤无源码材料，同时保留原工单。空 `base_id` 产生空起点。每批最多三个 Worker；后批仍读取同一个轮首视图。 [工单调度与物化](../../../planner_controller.py) · [轮次派发](../../../planner_controller.py)

## 3. Worker 编辑、测评、修复及退出

1. 每项工单调用 `Execution(..., history=Archive(view), assignment=..., knowledge=...)`。Worker 获得私有 Episode Archive、可写候选副本、公开任务契约、输入说明及文件客户端。预算由外层预留。模型可自行检查历史、选择实现、编辑和回退、组合局部路径、设计覆盖完整 workload 的 Shape dispatch。工单文本中的优化建议随 Prompt 原样给出。 [Worker 初始化](../../../standalone.py) · [模板渲染](../../../worker_prompt.py)
2. Worker 使用 `evaluate.py` 或 `archive.py`。客户端在 `.harness-ipc` 投递文件请求，宿主 Bridge 串行处理该 Episode 的测评请求。每次测评先落 `s-…` pending 回执，冻结当前源码包，产生内容寻址 `c-…`；确实进入评价时另建 `e-…` 工件目录。失败、重复、局部以及到限后被拒的尝试都可以留下回执，无法冻结时源码 ID 可空。 [文件桥](../../../../experiment-tools/shape_harness/bridge.py) · [回执与源码冻结](../../../standalone.py)
3. 受信评价器使用冻结副本，走共享 GPU 锁。prepared 路径可先执行 CPU 准备，持锁后发放 GPU 运行许可。全量 `evaluate` 测全部 workload 和搜索 seeds；`check` 可限定 Shape/UUID 和一个搜索 seed；`profile` 核对指定 Shape 的搜索覆盖，并记录选中 workload 与 seed 的 NCU 捕获。局部诊断仅生成诊断证据。Worker 读回执并继续在同一 turn 内迭代。GDN 结构化实现约束当前可为 `unverified`；若任务强制此项，则缺少通过判定或明确失败的结果不能晋级。GDN 的性能目标值为规划目标，程序按有效全量计时排序。 [共享锁及准备](../../../../experiment-tools/shape_harness/evaluation.py) · GDN evaluator · [结果校验](../../../standalone.py)
4. turn 完成、后端错误、取消或预算触发结束。Bridge 拒收新请求并关闭，待结算的证据留盘；写 `search-events.jsonl`、`episode-closed.json`、`execution.json`，复制符合要求的 notes。P0/P1 Worker 使用 `finalize=False`。Controller 只从该 Worker 合并其新产生的搜索回执、源码和公开诊断，给回执补宿主来源。原评价、协议和 Prompt 仍在发出该回执的 Episode。 [退出检查点](../../../standalone.py) · [归档结算](../../../planner_controller.py)

## 4. 跨轮、预算和恢复

| 机制 | 作用 |
| --- | --- |
| 回合屏障 | Controller 写 `dispatch.json`，将轮号追加到 `execution.json.rounds` 并清空活动轮；下一次 `begin_round` 才发布累积回执和历史。未派工的条目标 `not_dispatched_budget`。 [回合收尾](../../../planner_controller.py) |
| 轮首额度 | 先计算 `min(max_workers, 剩余 Token - Proposer 数 - 1)`。Token 与有效时间按 `(Proposers + 1 + 本轮 Worker 上限) × 剩余轮数` 分摊，Token 向下取整、下限为 1。Proposer 批次还需保留至少 1 Token 给后续，Integrator 使用即时余量。 [资源及轮首](../../../planner_controller.py) |
| 批次额度 | Worker 每会话取轮首额度与本批均分余量的较小值，墙钟按批次启动时的剩余值发放；可选 GPU 余量均分。Worker 单评价的超时按剩余 GPU 额度收紧，prepared 路径 CPU 准备也可能占该超时。 [Worker 预算](../../../planner_controller.py) · [超时收紧](../../../standalone.py) |
| 用量与排队 | 每次 Token 按输入减缓存加输出结算。规划每批有效时间按最慢调用计，Worker 有效时间按 Episode 求和并扣 GPU 排队、另记模型槽等待。任务墙钟从首次运行开始计，包括等待与暂停。GPU 账以实际持锁时间结算。模型槽锁与 GPU 文件锁是两套，同一 GPU 锁路径派生三个跨进程模型槽。 [规划结算](../../../planner_controller.py) · [Worker 结算](../../../planner_controller.py) · [模型槽](../../../model_slots.py) |
| 检查点 | `--resume` 检查配置、初始参数和 Prompt 版本，复用已结算的调用与 Worker。有可信后端结算文件可补规划用量；已关闭且回执完成的 Worker 可用检查点补结算。缺可信用量或回执仍在途则保留待恢复。已写 `verification_pending` 的中断终验要求检查留存记录。 [恢复](../../../planner_controller.py) · [Worker 检查点恢复](../../../planner_controller.py) · [终验恢复边界](../../../planner_controller.py) |

预算监控在宿主：用量通知达阈值会触发 `turn/interrupt`，在途模型调用可能发生 Token 超额；测评资格另在宿主复核 active/wall、是否已发中断，以及 GPU 额度。无法开启下一轮为 `budget_exhausted`，达到最大轮数为 `round_limit`，空有效计划为 `planner_empty_plan`，无效或不完整规划保留相应状态。最终运行状态与搜索停因分别保存。 [后端监控](../../../../experiment-tools/shape_harness/codex_backend.py) · [资格](../../../standalone.py) · [停因](../../../planner_controller.py)

## 5. 最终选定和独立验收

`PlannerRun.finish` 只纳入本次已结算 Worker 发出的、未导入、`qualified=true` 的搜索回执。`Execution.score` 用加权平均对数加速比排序，延迟目标则按加权对数延迟最小化。同分使用最早提交时间和提交 ID。终验前写 `verification/final.json` 的 `verification_pending`、被选提交与源码哈希；随后用独立评价子进程和 final seeds 测冻结副本。CPU 为 101、102；GDN live 配置从冻结任务继承 101、102、103。验收仍检查正确性、覆盖与源码身份，成功才生成 `verification/delivery`，失败保留原选中和复测证据，当前流程到此结束。根 `final.json` 会改写引用路径。`recommend` 只记 Worker 推荐，Planner 级 verifier 的推荐字段保持 null，独立 Standalone 可保存该 Episode 推荐值。 [排序与验收](../../../standalone.py) · [Planner 终验](../../../planner_controller.py) · 旧批次冻结 seeds

## 6. 与早期 Baseline 的关系

`experiment-tools/shape_harness` 是较早的独立入口，包含父本选择、serial 和不同的 Codex 预算模式。当前 Prototype 共享其 app-server 后端、文件桥、评价与存储模块。旧运行 `agent_calls/a000001`、旧 `attempts` 目录和 Prompt 的父本/逐 Shape 注入模式以各自配置为准。当前 P0 是本版 P1 的单规划 Agent 对照；P0/P1、单 Worker 和旧 Baseline 的记录需要按入口与版本识别。 [旧版入口](../../../../experiment-tools/shape_harness/__main__.py) · [旧版 Controller](../../../../experiment-tools/shape_harness/controller.py) · [本版调用](../../../standalone.py)
