# 何时有机会改变决定？从历史记录核对四个场景

> 研究提案。文中对已归档运行的引用供定位案例，原始轨迹与会话未分发。复算片段只说明历史计算方法。

[回到方案](README.md) · [验证协议](PROTOCOL.md)

这是对已有档案的探索性核查。所有切点都在看过历史结果后选取，用来找设计漏洞。**历史后缀只能说明后来发生了什么，不能回答若当时多问一句会怎样。** 以下“准备、发送、撤回”均为新设计在这些情境中的拟议动作。

## 先看时间尺度

读取现有十条 `*-prototype-*` 记录，含中断和扩域运行。分别沿每个 Worker 的 search-events.jsonl 示例，取搜索阶段每次全量 `evaluate.returned` 到下一次全量 `evaluate.submitted` 的墙钟差。包括失败与同源复测。每条 Worker 最后一份回执无后继，不配对。不同 Worker 绝不相连。

| 运行 | 全量回执 | 有后继 | < 1 秒 | < 30 秒 | 中位秒数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DSA Dynamic | 60 | 54 | 29 | 44 | 0.406 |
| DSA V1 | 55 | 47 | 20 | 44 | 5.712 |
| DSA V2 | 71 | 65 | 34 | 50 | 0.366 |
| GDN Dynamic | 52 | 46 | 23 | 30 | 1.056 |
| GDN V1 | 52 | 43 | 30 | 36 | 0.266 |
| GDN V2 | 55 | 49 | 21 | 35 | 6.486 |
| MoE Dynamic | 32 | 28 | 3 | 8 | 119.069 |
| MoE V1 中断 | 11 | 9 | 0 | 2 | 277.838 |
| MoE V1 扩域 | 7 | 5 | 1 | 2 | 61.207 |
| MoE V2 | 14 | 8 | 1 | 3 | 37.913 |
| **合并间隔** | **409** | **354** | **162** | **254** | **3.520** |

**能推出什么。** 如果问题必须等上一条回执写入后才开始生成，且要在下一条全量请求进入宿主前送达，162/354 个间隔连一秒都没有。工程上应支持预备、过期和跳过。1 秒与 30 秒只是描述尺度，未测量 Guide 实际延迟。

**不能推出什么。** 记录时间来自[评测宿主](../../standalone.py)。Worker 可能还没读到回执，也可能早已排好一批命令。间隔中还可能有快检、profile、排队和编辑。这些数值不表示模型思考时间、可干预率或不同模式的优劣。合并中位数按间隔计算，354 个间隔并非独立实验。

### 复算一

两个 Python 片段均从工作区根目录运行，仅读既有文件。下段同时核对回执 ID 与每条运行的全量提交清单。

```python
from pathlib import Path
from datetime import datetime
from statistics import median
from csv import DictReader
import json

all_gaps = []
for run in sorted(Path("Kernel_Trace").glob("*-prototype-*")):
    gaps, returned = [], []
    for f in sorted((run / "trace/workers").glob("*/search-events.jsonl")):
        prev = None
        for line in f.read_text(encoding="utf-8-sig").splitlines():
            e = json.loads(line)
            if e.get("phase") != "search":
                continue
            now = datetime.fromisoformat(e["at"])
            if e["operation"] == "evaluate.submitted" and prev is not None:
                gaps.append((now - prev).total_seconds())
                prev = None
            if e["operation"] == "evaluate.returned":
                assert prev is None
                returned.append(e["submission_id"])
                prev = now
    with (run / "submissions.csv").open(encoding="utf-8-sig") as f:
        assert sorted(returned) == sorted(r["original_id"] for r in DictReader(f))
    assert min(gaps) >= 0
    print(run.name, len(returned), len(gaps), sum(x < 1 for x in gaps),
          sum(x < 30 for x in gaps), round(median(gaps), 3))
    all_gaps.extend(gaps)
print(len(all_gaps), sum(x < 1 for x in all_gaps),
      sum(x < 30 for x in all_gaps), round(median(all_gaps), 3))
```

## 场景一　GDN Goal，先查旧判断的适用范围

**时点 A。** 读到 0019时，0017、0018、0019 搜索分为 143.05×、149.42×、157.06×。已准备 CUDA 替代实现。没有理由用接下来才发生的停滞打断当时的改进。

**时点 B。** 读到 0025时，0020–0025 六份不同源码均通过全量搜索检查，最佳 0022 为 155.01×。下一条提交命令在约 11.235 秒后启动。已有预备的短输入展开，不能假设 Guide 来得及，也不能因为六次未刷新就要求重写。

**核查一，是否真的漏掉布局比较？** 看0011、0013及0019中的递推布局、行数、预计算和 launcher。前两项已共用 C++ 启动方式，后一项改变了工作量分配。截至 0025 未在全量源码谱系找到保持 0019 条件的 32-lane 递推对照。不能排除私有草稿、仅编译或未归档的验证。若计划确实依赖旧结论才问。这里的布局同时涉及每线程元素分工，不能将差异全归因于 lane 数。

**核查二，为什么不直接推荐重启分块？** 保持 0010 的 chunk16 不变，用相同 UUID 对齐各版递推。对每个 Shape 求“递推延迟 / 分块延迟”的几何均值，再给长输入组的 20 个 Shape 等权。比值大于 1 表示 0010 较快。

| 递推参照 | 0007 | 0011 | 0013 | 0014 | 0017 | 0018 | 0019 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0010 胜出的 Shape 数，T ≥ 2048 | 17 | 17 | 9 | 5 | 3 | 5 | 3 |
| 长输入组几何均值 | 1.1362 | 1.1473 | 0.9759 | 0.8638 | 0.7397 | 0.9996 | 0.6554 |

跟随 §3.2 的长输入分组。这是跨时点搜索回执的描述，未做交错复测。旧版本优势会随对照改变，0018 的胜数与几何均值还说明“赢几个”和“赢多少”不能互相替代。可以排低恢复 0010 原样实现的优先级，仍然保留改变串行依赖这一研究问题。

**事后边界。** 其后 33 次全量请求均保留逐 token 状态递推，仅 0043 刷新约 0.66%。这可以解释为什么值得研究路径依赖，不能作为 0019 或 0025 的实时触发量。Goal 是单 Agent 历史，不能当作新接口已经运行的记录。

### 复算二

```python
from pathlib import Path
from csv import DictReader
from statistics import geometric_mean as gm

run, = Path("Kernel_Trace").glob("*-gdn-codex-goal-6h")
def lat(i):
    with (run / f"{i:04d}/evaluation/workloads.csv").open(encoding="utf-8-sig") as f:
        rows = list(DictReader(f))
    assert len(rows) == 100 and all(r["all_pass"] == "True" for r in rows)
    return {(r["shape"], r["workload_uuid"]): float(r["candidate_median_us"]) for r in rows}

chunk = lat(10)
for i in (7, 11, 13, 14, 17, 18, 19):
    direct = lat(i)
    assert len(direct) == 100 and direct.keys() == chunk.keys()
    shapes = {s for s, u in direct if int(s.split("_")[0][1:]) >= 2048}
    ratios = [gm(direct[k] / chunk[k] for k in direct if k[0] == s) for s in sorted(shapes)]
    print(i, sum(r > 1 for r in ratios), len(ratios), round(gm(ratios), 4))
```

## 场景二　DSA Dynamic，撤回已被 Worker 覆盖的问题

- **提问前。** 第二轮第二张工单已有逐 UUID 核对、接近时复测的安排。协议 L1034中，0015 → 0035 总分 148.39× → 150.22×，t8 的 8 个 UUID 几何均值 109.87 → 117.77 μs，t1 为 58.37 → 39.30 μs。值得记录归因疑点，先看它如何解释。
- **撤回条件。** L1167明确指出总分高而 t8 慢，并提出复测。关于“注意到错位没有”的问题到此失效。关于“是否应把这一改动推广”的决定仍需新的相关证据。
- **后验。** L1732给出复测；0035 和 0040源码相同，t8 变为 100.71 μs，整题 133.53×。重测一方能暴露波动，尚不能确定相对收益。原有工单已经影响了 Worker，不能把此例当作完全无指导的自然对照。

## 场景三　GDN V1，把已启动的比较与新问题分开

第二轮派工已经安排确认短输入收益。脚本 L196等待 A1，再执行 B1、B2、A2。全量记录中 0011–0014 得分依次为 213.08×、211.57×、212.19×、205.09×。后两次提交距前一回执仅约 0.113 和 0.106 秒。第一对和后一对排序相反，此时应保留不确定性。

这是早先的分配经验已经进入工单并得到执行的例子，说明中途再提醒一次会重复。另一个容易误记的结果是终选 0021 与 0007 同源。再次量到高分可以改变排名，不能把已有源码算作此刻发现的新实现。

## 场景四　MoE Dynamic，正确性诊断也可能在推进

在第二轮第一名 Worker 的 L1555，它自己的首份全量 0023 仅 4/17 个 Shape 全通过。对 t56、t32 的局部检查已使它从怀疑路由转向投影算术，正在验证 t56。此时保护这项能区分解释的诊断，暂不推性能路线。

全局列表中 0019–0028 连续十次都只有 4/17，但九次来自同轮另一名 Worker。把这十次合并触发会泄漏同轮信息，其中还包括未来提交。后续记录显示 0029 达到 16/17，0032 搜索全通，独立终验仍在 t52 失败。可据此检查系统是否区分诊断进展、搜索正确和可交付，不能把这段时间标成性能停滞。

**对规则的反向测试。** 打乱未来回执、移除同轮兄弟日志或替换终验分数，截止点的 Guide 输入和已冻结的动作都应不变。仅改变当前公开计划，例如将“正在做对照”改为“只按总分推广”，才应允许决定改变。后一项是合成检查，不是历史事实。
