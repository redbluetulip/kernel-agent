# 搜索与调度工具

[conflict_search](conflict_search/README.md) 保存联合选择父候选和目标 Shape 的早期 CPU 原型。[shape_harness](shape_harness/README.md) 只选择父候选，保留完整的候选池、评测通信、预算和调度实现。[Prototype v1](../prototype_v1/README.md) 继续通过同级目录导入它。

在本目录执行以下命令。示例输出位置须事先不存在。

```bash
python -B -m shape_harness demo --output ../../shape-demo
python -B -m unittest discover -s shape_harness -t . -v
python -B -m unittest discover -s conflict_search -t . -v
```

[早期并行调度器](parallel_runner.py) 保留 Linux 上的任务筛选、并发和状态记录逻辑。私有认证、任务执行入口和恢复配置没有随附，调用方需要提供 Worker。[独立调度测试](test_parallel_runner.py) 使用模拟进程与文件锁，依赖 Linux 的 fcntl。

历史实验最多三个独立会话并行，GPU 测评、NCU 与终验共用一把全局锁，排队单独记账。已完成任务跳过，部分执行需显式恢复。旧运行时与当前源码有版本差异，真实部署需另备受控模型、评测环境和冻结数据。
