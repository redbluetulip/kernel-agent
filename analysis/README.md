# 离线分析

在仓库根目录执行 `python -X utf8 analysis/recompute.py`。脚本只读本目录与 [experiments](../experiments/README.md) 的 CSV，标准库即可运行。

## 历史分析脚本

| 用途 | 入口 |
|---|---|
| A800 轮次审计与工作负载划分 | [audit_remote_rounds.cjs](a800/audit_remote_rounds.cjs) · [audit_historical_matrix.py](workload-partition/audit_historical_matrix.py) |
| 轨迹索引、窗口与检索回放 | [build_index.py](trajectory/build_index.py) · [sample_windows.py](trajectory/sample_windows.py) · [archive_shortlist.py](trajectory/archive_shortlist.py) |
| 中期报告跨运行分析与 GDN 案例 | [analyze.py](chapter3-cross-run/analyze.py) · [build_case.py](chapter3-gdn-goal-6h/build_case.py) · [提示对照复算](gdn-guidance/recompute.py) |
| 公开基线测量与换算 | [measure.py](public-baselines/measure.py) · [rebase.py](public-baselines/rebase.py) · [calibrate_paged.py](public-baselines/calibrate_paged.py) |

这些历史入口依赖完整轨迹、冻结测量或上游源码。部分会写入结果或更新报告，测量脚本还需要 GPU。直接从随附 CSV 复查数字请用本目录的 [recompute.py](recompute.py)。

## 公开数据

| 文件 | 数据范围与口径 |
|---|---|
| [runs.csv](runs.csv) | 20 条运行的 ID、任务、模型、有效预算、提交数、停因、两种分母及终验次数。空值表示不可用。 |
| [baselines.csv](baselines.csv) | 在 RTX 4060 Laptop 上测得的 123 条公开参考延迟，单位为微秒。 |
| [candidate_routes.csv](candidate_routes.csv) | 779 次全量提交，按运行和编号关联。含失败、重复源码、路线分类和冻结参考搜索分。 |
| [windows.csv](windows.csv) | 每条运行三种窗口定义。primary 使用人工定位的里程碑，peak90 和 matched 用于敏感性分析。 |
| [retrieval.csv](retrieval.csv) | 10 条历史运行多个前缀的离线检索结果。按 run、distinct_sources、k 和 split 定位。 |

## 分数

`original_*` 使用各批次冻结的资格参考。`best_public_search_speedup` 与 `public_final_speedup` 用同机公开实现重新计算，分别对应搜索和独立终验。GDN 和 DSA 共 16 条运行、639 次提交有完整公开成绩。MoE 没有合格公开分母，不能以零代替。历史归档使用当次实测回执；相同源码重测时控制器保留的分数可能不同。

按相同 Shape 和 workload UUID 对齐。每个 Shape 采用通过其全部 workload 且几何平均延迟最低的受测公开实现。GDN 的 58 个 Shape 使用 FLA recurrent，19 个使用 FP32 chunk。DSA 使用 Dogacel 的 final 与 exp8。公开基线和归档候选来自不同测量批次，接近 1× 的差异需要谨慎解释。

[脚本](recompute.py) 用每个 workload 的公开延迟除以候选延迟，依次在 Shape 内、Shape 间和三轮间等权取几何平均。GDN 四份源码各 3 轮、每轮 100 个 workload；按区组比较 A 与 B，预期为 1.304273×。表格支持数值复算，完整源码与计时原样本未分发。

## 搜索集中度与检索

[原窗口计算函数](windows.py) 保留前后窗口切分、计时重叠处理和路线频率计算。只计每份源码首次获得完整分数的记录。里程碑回执前已发出的后续请求不进入后窗。两边各至少四份不同源码才能配对。主分析中 GDN Goal 六小时个案单列，其余 19 条里有 11 条满足条件，9 条后期主导路线占比上升。路线标注与里程碑是历史分析输入，脚本不会自动从代码推断。

[检索函数](shortlist.py) 使用逐 Shape 对数延迟。取各运行最后一个可用前缀、k=3，对比 aggregate 与 coverage。回放只给出已测候选的逐 Shape 包络，未测实际分派或合并成本。复查得分可用随附表格，从头回放还需原始计时样本。
