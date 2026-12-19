# 自研框架与实验脚本

从[实验记录](README.md)可以追到当时的协议、结果与中断情况。这里按文件名列出我们编写的控制器、评测接口、实验驱动与分析脚本。外部系统只收录本项目的接入代码，具体版本见 [THIRD_PARTY.md](../THIRD_PARTY.md)。

## 先看一个完整例子

在信息反馈试点中，同一个 Agent 可以得到不同粒度的性能信息。

1. [study.json](kernel-information-feedback/study.json) 列出任务、Shape、重复、分组顺序和预算。最初设计 27 个组合，其中 9 个进入首轮试点。[raw-ncu/study.json](kernel-information-feedback/raw-ncu/study.json) 是后加的原始 NCU 对照，首轮另有 3 个组合。
2. [runner.py](kernel-information-feedback/runner.py) 组织一次会话，[controller.py](kernel-information-feedback/controller.py) 累计 token 和有效用时，决定继续还是停止。
3. [gateway.py](kernel-information-feedback/gateway.py) 接收候选并调用评测。[policy.py](kernel-information-feedback/policy.py) 决定哪些结果对 Agent 可见。[raw_policy.py](kernel-information-feedback/raw-ncu/raw_policy.py) 处理补充对照的反馈。
4. [finalize.py](kernel-information-feedback/finalize.py) 独立复测候选，[analyze.py](kernel-information-feedback/analyze.py) 汇总记录。查看 [pilot.csv](kernel-information-feedback/pilot.csv) 核对实际完成的条件。公开配置保留实验设计，关闭了真机启动，任务文件仅保留名称和形状信息。

在仓库根目录使用 Python 3.11 运行下面两条命令。第一条用模拟回执在同一会话中推进三轮，应输出 `completed_turns = 3`、`cumulative_tokens = 270`。第二条用随附的延迟中位数重算 32 个 Shape 之间的排序距离，需要 NumPy。

```bash
python -B -X utf8 experiments/kernel-information-feedback/runner.py --simulate
python -B -X utf8 experiments/e1-shape-conflict/code/check_matrix.py
```

## 早期框架与评测

| 实验 | 实现入口 | 当时解决的问题 |
|---|---|---|
| A800 基线 | [run_pilot.py](early-baselines/a800/run_pilot.py) · [补批驱动](early-baselines/a800-remaining/run_pilot.py) · [summarize_pilot.py](early-baselines/a800/summarize_pilot.py) | 调度 Atrex 与 Simple Loop，记录尝试和有效计时。 |
| 单算子与多轮搜索 | [run_experiment.py](early-baselines/fused/run_experiment.py) · [run_study.py](early-baselines/episode-trials/run_study.py) · [atrex_trial_capture.py](early-baselines/episode-trials/atrex_trial_capture.py) | 在长程运行中捕获候选，区分尝试、计时与最后选中的实现。 |
| 扩充与连续运行 | [screen_shapes.py](early-baselines/episode-extension/screen_shapes.py) · [run_remaining.py](early-baselines/episode-extension/run_remaining.py) · [run_continuous.py](early-baselines/continuous/run_continuous.py) · [task_worker.py](early-baselines/continuous/task_worker.py) | 筛选任务，比较独立 Episode 和连续运行的组织方式。连续方案保留了代码，未确认完整运行。 |
| JustGoal 固定评测 | [appserver_campaign.py](justgoal-fixed-eval/appserver_campaign.py) · [tasks.py](justgoal-fixed-eval/tasks.py) · [evaluate.py](justgoal-fixed-eval/evaluate.py) · [freeze_baselines.py](justgoal-fixed-eval/freeze_baselines.py) | 固定工作负载和参考实现，分离搜索与终验。反馈实验复用这套评测源码。 |
| R3 低保真反馈 | [selection_fidelity.py](r3-feedback/src/selection_fidelity.py) · [generation_runner.py](r3-feedback/src/generation_runner.py) · [run_pilot.py](r3-feedback/scripts/run_pilot.py) · [experiment.yaml](r3-feedback/configs/experiment.yaml) | 分别研究低成本信号能否排对候选、能否帮助生成。只有准备与模拟证据。 |
| KernelMem × AtrexBench | [tasks.py](kernelmem-atrex/bridge/tasks.py) · [evaluator.py](kernelmem-atrex/bridge/evaluator.py) · [runner.py](kernelmem-atrex/scripts/runner.py) | 将任务契约、正确性检查和性能测量接入外部框架。保留适配和预检逻辑。 |

## 多 Shape 与搜索调度

| 实验 | 实现入口 | 可以追踪的决策 |
|---|---|---|
| E1 冲突任务 | [workloads.py](e1-shape-conflict/code/workloads.py) · [candidates.py](e1-shape-conflict/code/candidates.py) · [measure.py](e1-shape-conflict/code/measure.py) · [analyze.py](e1-shape-conflict/code/analyze.py) | 如何生成输入、构造候选池并区分高低冲突。结果见[任务构造记录](e1-shape-conflict/README.md)。 |
| 选父与并行 | [Conflict Search](../experiment-tools/conflict_search/README.md) · [Shape Harness](../experiment-tools/shape_harness/README.md) · [parallel_runner.py](../experiment-tools/parallel_runner.py) | 从同时选父候选和目标 Shape，转向只选父候选，由 Agent 决定优化方向。 |
| Shape 准入 | [catalog.py](justgoal-shape-qualification/catalog.py) · [qualify.py](justgoal-shape-qualification/qualify.py) · [summarize.py](justgoal-shape-qualification/summarize.py) | 哪些工作负载适用于本机，参考实现能否通过正确性和计时检查。 |
| Harness 与串行搜索 | [prepare_gdn_six_hour.py](shape-harness-vs-serial/prepare_gdn_six_hour.py) · [run_gdn_cached.py](shape-harness-vs-serial/run_gdn_cached.py) · [justgoal_evaluator.py](shape-harness-vs-serial/justgoal_evaluator.py) · [report_justgoal.py](shape-harness-vs-serial/report_justgoal.py) | 如何准备对照、复用有效回执和复查评分。另存当时的 [Controller](shape-harness-vs-serial/runtime/shape_harness/controller.py) 与[选父策略](shape-harness-vs-serial/runtime/shape_harness/selection.py)，与主工具目录中的版本有差异。 |
| 外部搜索系统 | [Atrex](open-kernel-agents/atrex/contract.py) · [KDA 工作流](open-kernel-agents/kda/workflow/driver.py) · [K-Search](open-kernel-agents/k-search/launch.py) · [批次调度](open-kernel-agents/launch_atrex_kda_batch.py) | 追踪各系统如何接收同一任务、提交候选和选择终验源码。不同系统的模型和工作流仍有差异。 |

## 从观察搜索到任务内指导

| 实验 | 实现入口 | 对应证据 |
|---|---|---|
| Observer 回放 | [build_packets.py](../prototype_v1/research/observer-experiment/build_packets.py) · [run_replay.py](../prototype_v1/research/observer-experiment/run_replay.py) · [aggregate.py](../prototype_v1/research/observer-experiment/aggregate.py) | 如何准备可见证据和汇总判断。原始会话和回放包未分发。 |
| Prototype 跨任务分配 | [run.py](../prototype_v1/experiment/cross-task-allocation/run.py) · [development_comparisons.py](../prototype_v1/experiment/cross-task-allocation/development_comparisons.py) · [report.py](../prototype_v1/experiment/cross-task-allocation/report.py) | [轮首规划、经验与失败记录](../prototype_v1/experiment/README.md) |
| 新任务接入 | [TopK 评测](../prototype_v1/experiment/ada-topk/evaluate.py) · [Paged GQA 评测](../prototype_v1/experiment/ada-paged/evaluate.py) | [TopK](../prototype_v1/experiment/ada-topk/README.md) 和 [Paged GQA](../prototype_v1/experiment/ada-paged/README.md) 的基线与评测工作流检查 |
| GDN 0019 | [build_checkpoint.py](gdn-0019-guidance/build_checkpoint.py) · [campaign.py](gdn-0019-guidance/campaign.py) · [rolling.py](gdn-0019-guidance/rolling.py) | 读到 0019 回执时的恢复边界、两条提示、分支调度与交错终验。见[对照协议](gdn-0019-guidance/protocol.json)。 |
| 同期公开基线 | [prepare.py](expert-baseline-comparison/prepare.py) · [score_seven.py](expert-baseline-comparison/score_seven.py) · [rebase.py](../analysis/public-baselines/rebase.py) | [逐组终验](expert-baseline-comparison/seven-final/终验报告.md)与[公开参考口径](../analysis/README.md) |

## 验证与使用边界

下列测试使用模拟进程、合成数据或公开配置。在各行指定的目录运行。

| 工作目录 | 命令 |
|---|---|
| `experiments/kernel-information-feedback` | `python -B -X utf8 -m unittest discover -s tests -p test_runner.py` |
| `experiments/kernel-information-feedback` | `python -B -X utf8 -m unittest discover -s tests -p test_policy.py` |
| `experiments/shape-harness-vs-serial` | `python -B -X utf8 -m unittest test_run_gdn_cached` |
| `experiments/r3-feedback` | `python -B -X utf8 -m unittest discover -s tests`，需 PyYAML 和 NumPy。[模型配置](r3-feedback/configs/model.yaml)是模拟模板。缺少[指定版本](r3-feedback/configs/upstream_lock.json)的外部仓库时，相关测试会跳过。 |

其他历史驱动用于查阅实验实现。部分脚本会执行候选、连接模型、占用 GPU 或向批次目录写结果。请在隔离的工作副本中使用，先检查输入路径与资源配置。公开版对本机路径使用占位符，保留原始运行 ID、随机种子和必要的历史输入标识。部分真机启动入口已停用。

- Linux 进程控制、文件锁和沙箱依赖原有工具链。模型认证、私有启动器、上游克隆和部署补丁未随附。Prototype 真机脚本依赖原有的 `live_config` 和 GPU 启动环境，公开主程序保留 [CPU 验证入口](../prototype_v1/README.md)。
- Atrex 的本机工具链配置、K-Search 的在线客户端初始化和 vLLM 的外部源码加载器已移除。可阅读搜索调度、回执处理与评分实现，直接调用上述接入点会提示缺少部署组件。
- 冻结输入、逐次测量目录、原始会话和完整检查点未分发。GDN 的历史离线集成测试也需要检查点。要直接复算论文中的搜索集中度与 GDN 提示对照，使用 [analysis/recompute.py](../analysis/recompute.py)。
