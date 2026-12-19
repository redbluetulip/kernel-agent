# Prototype v1

当前研究原型复用 [Shape Harness](../experiment-tools/shape_harness/README.md) 的评测、存储和 Agent 接入，在此基础上实现多轮规划、独立 Worker、任务内分析与跨任务学习。

## 运行 CPU 示例

从仓库根目录运行。两个输出目录都需要是新路径。仅需 Python 3.11 标准库。

```bash
python -X utf8 prototype_v1/verify_cpu.py --output ../kernel-agent-cpu-demo
python -X utf8 prototype_v1/verify_extension.py --output ../kernel-agent-extension-demo
```

- [基础示例](verify_cpu.py) 使用模拟进程贯穿正常命令行与文件通信。A 从零开始，B 导入初始候选和历史参考。查看 `summary.json` 与两次执行各自的 `final.json`。示例主动触发无候选、验证失败和预算耗尽，顶层结果应为 `passed`。
- [扩展示例](verify_extension.py) 检查不同的分配方式、经验更新、策略学习、恢复与留出任务隔离。结果在 `verification.json`。这里的性能向量由程序生成。
- [单元测试](test_planner.py) 可从仓库根目录运行 `python -B -X utf8 -m unittest discover -s prototype_v1 -v`。

## 按一次搜索阅读代码

| 环节 | 实现 | 可以追踪的问题 |
|---|---|---|
| 预算与执行 | [standalone.py](standalone.py) · [search_clock.py](search_clock.py) · [model_slots.py](model_slots.py) | 如何区分有效时间、排队和预算中断？ |
| 规划 | [planner.py](planner.py) · [planner_controller.py](planner_controller.py) | P0 怎样生成工单？P1 如何隔离提案、整合与派发？ |
| Worker | [worker_prompt.py](worker_prompt.py) · [角色 Prompt](prompts/README.md) | 每个 Worker 收到哪些历史信息和可用工具？ |
| 归档 | [archive_store.py](archive_store.py) · [archive_client.py](archive_client.py) | 怎样识别相同源码，保留来源、实测结果和失败？ |
| 任务内更新 | [intra_task.py](intra_task.py) · [extension.py](extension.py) | 如何将上一轮实测转为下一轮可见的知识？ |
| 跨任务学习 | [cross_task.py](cross_task.py) · [learning_store.py](learning_store.py) | 哪些开发轨迹可以参与学习？如何冻结版本？ |
| 学习形式 | [experience_evolution.py](experience_evolution.py) · [prompt_evolution.py](prompt_evolution.py) | 如何更新经验条目或分配策略？ |

控制器在 Worker 工作区生成 `evaluate.py`，并把 `archive_client.py` 放入该工作区。客户端对 `evaluate` 的导入在执行时解析。

## 设计与实验

[最初构想](docs/IDEA.md) · [规划与执行流程](docs/guides/Harness_Implementation_Walkthrough/WORKFLOW.md) · [扩展架构](docs/design/Prototype_Extension/ARCHITECTURE.md) · [经验学习流程](docs/guides/Harness_Implementation_Walkthrough/EXTENSION.md) · [实验结果](experiment/README.md)

这些文档保留各阶段的设计假设。真实验收状态以实验记录为准。

## 公开版适配

- [GDN 配置](gdn.py) 从 [任务数据](fixtures/gdn_task.json) 读取 11 个必要字段。它们来自 `gdn_fwd-aggregate-r1.json` 的 task 部分，保留 77 个 Shape 与 100 个 workload 的身份、权重和参考值。
- [缓存路径函数](fixtures/oracle_path.py) 原样提取自历史 `justgoal_evaluator.py`。基础示例对模拟回执继续检查相同路径规则，无需加载 GPU 运行时。
- 公开的 Prototype 命令行仅接受可信 CPU 夹具配置。真机部署还需要隔离启动器、托管模型服务、CUDA、NCU、任务数据、冻结评测器及跨进程 GPU 锁。历史文稿中的真机命令和路径仅描述原有环境。
- 两项测试的临时目录改用系统临时位置。各类测试、示例和真实批次使用不同证据来源。
