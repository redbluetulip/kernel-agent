"""Render the reviewed static selection manifest as repository documentation."""
import json
from collections import Counter
from pathlib import Path

root=Path(__file__).resolve().parents[1]
m=json.loads((root/"task_manifest.json").read_text())
rows=[
    "# AtrexBench 本机任务筛选",
    "",
    "目标：RTX 4060 Laptop，8GB 显存。筛选日期：2026-11-03。",
    "",
    "本清单仅经过静态分析，没有生成真实 GPU 输入、运行参考算子、调用 DeepSeek 或测量显存。保留原始 shape ID、输入参数、dtype 和参考实现；没有把大 shape 缩小后冒充原题。",
    "",
    "## 筛选规则",
    "",
    "- 审阅 12 类算子的 input.py/reference.py，建立输入字节数公式；其余 18 类暂缓，不能据此认定它们无法在本机运行。",
    "- 总输入上限 64 MiB；显存规划包络为 `512 MiB + 24 × 输入字节数`，上限 3072 MiB。系数覆盖独立输入副本、FP32 中间张量、输出与误差检查缓冲；不是测量或峰值保证。",
    "- 对 GEMM/卷积等设参考运算量上限 4×10^9 FLOPs。没有针对生成实现的运行时或额外显存作保证。",
    "- 在符合条件的原始配置中，按输入字节数取小、中、大三个代表规模；中间目标取几何中点，重复规模去重。这是输入规模抽样，不是根据运行成绩挑选。",
    "- gated_rms_norm 和 moe_sum_reduce 的全部原始 shape 超过本次保守输入预算，因此暂不进入初始队列。",
    "- 启动及每个任务前要求至少 4096 MiB 空闲显存，任务串行执行。实际峰值、数值行为及 profiling 兼容性留待用户授权实验后确认。",
    "",
    "## 队列",
    "",
    "| 队列 | 任务数 | 默认轮数/任务 | 用途 |",
    "|---|---:|---:|---|",
    "| smoke | 1 | 3 | 第一次端到端流程检查，仍是实际实验，会调用 API |",
    "| starter | 10 | 10 | 5 类基础算子的较小两个配置 |",
    "| local-small | 30 | 10 | 10 类算子各三个配置 |",
    "",
    "同一个算子的不同 shape 是独立优化任务；结果不能解释为一个通用 kernel 覆盖该算子的全部 shapes。",
    "",
    "## 已选配置",
    "",
    "| 算子 | 原 shape ID | 原输入生成参数 | 输入 MiB | 规划显存 MiB | 起步集 |",
    "|---|---|---|---:|---:|---|",
]
for row in m["tasks"]:
    rows.append(f"| {row['operator']} | {row['shape_id']} | `{json.dumps(row['input_kwargs'],ensure_ascii=False)}` | {row['input_bytes']/1024**2:.3f} | {row['estimated_peak_bytes']/1024**2:.1f} | {'是' if row['task_name'] in m['suites']['starter'] else ''} |")
rows += ["", "## 全部 440 个原始配置的处理情况", "", "| 算子 | 已选 | 合规但未抽中 | 超预算排除 | 暂缓审阅 |", "|---|---:|---:|---:|---:|"]
for op in sorted({r["operator"] for r in m["inventory"]}):
    c=Counter(r["status"] for r in m["inventory"] if r["operator"]==op)
    rows.append(f"| {op} | {c['selected']} | {c['eligible_not_selected']} | {c['excluded']} | {c['deferred']} |")
rows += ["", "逐 shape 的完整参数、估算、来源文件 SHA256 与排除理由保存在 `task_manifest.json`。其中 selected=30、eligible_not_selected=108、excluded=54、deferred=248。", ""]
(root/"TASKS.md").write_text("\n".join(rows),encoding="utf-8")
