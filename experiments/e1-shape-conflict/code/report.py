import sys,json,math,html,hashlib,itertools
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'analysis'

def main():
    p=json.loads((ROOT/'protocol.json').read_text());m=json.loads((OUT/'matrix.json').read_text())
    s=json.loads((OUT/'validated-sets.json').read_text());proposal=json.loads((OUT/'proposed-sets.json').read_text())
    t=np.array(m['median_us']);ids=m['shape_ids'];configs=m['candidates']
    baseline=[c['id'] for c in configs].index('rec_bv8_w1_fused')
    cv=s['round_cv_median']*100;cv95=s['round_cv_p95']*100
    lines=['# E1：Shape Count × Shape Conflict 任务构造', '',
        '**范围：仅完成候选扫描、任务集合筛选和独立测量；尚未启动 Atrex 或通用 Agent 对比。**','',
        f"本次状态：`{s['status']}`。所有低/高标签都是候选池内的相对标签。",'',
        '## 来源与固定范围','',
        '- 算子：GDN，q/k 4 头、v 8 头，K=V=128；BF16 输入/输出，FP32 状态。',
        '- 32 个合成等长工作负载：序列数 N∈{1,2,4,8}，单序列长度 L∈{8,16,32,64,128,256,512,1024}，总 token 数 T=N×L。它们不是论文的原始捕获 shape。',
        '- 输入：固定随机种子；生成时对 q/k 做单位长度归一化，算子内部不额外归一化；状态幅度 0.1，A_log 围绕 -2。完整分布见 code/workloads.py。',
        '- FLA 固定版本：`'+p['fla_commit']+'`。不使用前几轮 Agent 的获胜代码或胜负结果。',
        '- 31 个发现候选：BV={4,8,16,32,64} × warps={1,2,4} × 融合/预计算门控，共30个递归配置；另加1个FP32分块包装。另有8个留出递归配置。',
        f"- 在全部 32 个 shape 上都通过发现阶段检查并有完整计时的候选：{len(configs)} 个。失败单元格：{len(m['excluded'])} 个，保存在 matrix.json 的 excluded 和原始记录中。",'',
        '## 测量协议','', '- 本版为 timing-v2：原版因短kernel空闲降频、较大轮间CV而被拒绝用于正式冲突划分；原始目录与数据均保留。仅修正计时，不依据Agent结果更改候选或shape。',
        '- 正确性：发现阶段 seed 0、1，验证阶段新 seed 17；与独立 FP64 递归参考比较全部输出和最终状态，检查输入不被修改。4个范围端点额外与官方参考核对。',
        '- 容差：BF16 atol=0.01, rtol=0.02；FP32 atol=0.0002, rtol=0.002。未为使候选通过而放宽。',
        '- GPU：RTX 4060 Laptop 8GiB；所有 GPU 测量持有此前约定的共享锁。',
        '- 每个阶段随机排列 shape；每个 shape 内进行3轮随机候选顺序，每轮9个计时样本，每个样本使用自适应次数CUDA Graph调用（目标约2ms，1–256次）；每个候选计时块前持续预热至少100ms。',
        '- 报告三轮中位数的中位数。这是图内稳态GPU延迟，包括候选门控预处理、类型转换；不包括主机调度/分配耗时，也不是冷缓存延迟。不同shape的轮次不是全局交错的。',
        f'- 验证矩阵的轮间CV：中位数 {cv:.2f}%，P95 {cv95:.2f}%。3轮不足以做强统计推断。','',
        '## 四个待评估任务集合','',
        '| 集合 | shape数 | 验证 D | 共享1实现损失 | 允许2实现损失 | 允许4实现损失 |',
        '|---|---:|---:|---:|---:|---:|']
    for g in s['sets']:
        a=g['validation']['discovery_pool'];reg=lambda k:f"{(a['portfolio'][str(k)]['geometric_slowdown']-1)*100:.2f}%"
        lines.append(f"| {g['id']} | {g['count']} | {a['D']:.3f} | {reg(1)} | {reg(2)} | {reg(4)} |")
    lines+=['','损失是相对逐shape最优候选的几何平均慢速百分比，不是 Agent 的实测成绩。D反映候选排序不同，不能单独代表实际性能取舍。','']
    lines+=['### 发现阶段的尺度匹配（几何均值）','','| 集合 | 总token数 | 序列数 | 单序列长度 | 默认FLA延迟 μs | 默认基线/逐shape最优 |','|---|---:|---:|---:|---:|---:|']
    for g in s['sets']:
        v=np.exp(g['features_mean'])
        lines.append(f"| {g['id']} | {v[0]:.1f} | {v[1]:.2f} | {v[2]:.1f} | {v[3]:.2f} | {v[4]:.3f}× |")
    lines+=['','这不是完全相等的匹配：允许几何均值尺度差≤1.5倍、基线优化空间差≤1.25倍，并约束log标准差。完整实际差值位于 proposed-sets.json 的 search 字段。跨2/8个shape的尺度也未保证相等；当前构造首先检查各shape数量内的冲突差异。','']
    for g in s['sets']:
        lines += [f"### {g['id']}",'',', '.join(f"`{x}`" for x in g['shape_ids']),'']
    lines+=['## 划分是否成立','',
        '| shape数 | 发现阶段匹配 | 新测量 D 差 | 新测量 C1 log差 | 三轮方向一致 | 留出配置方向一致 | 发现池验证通过 |',
        '|---|---|---:|---:|---|---|---|']
    for c in s['contrasts']:
        match=next(x for x in proposal['search'] if x['count']==c['count'])['matched']
        lines.append(f"| {c['count']} | {match} | {c['D_gap']:.3f} | {c['C1_gap']:.4f} | {c['all_three_rounds_same_direction']} | {c['heldout_direction_pass']} | {c['discovery_pool_validation_pass']} |")
    lines+=['','筛选阈值在集合选择前固定于 analysis/selection-rules.json。发现阶段要求 ΔD≥0.10、ΔC1≥log(1.05)，并限制 token数、序列数、序列长度、基线延迟、优化空间的log均值/标准差差异。验证要求 ΔD≥0.08、ΔC1≥log(1.03)且3轮方向一致。阈值是本试点的操作定义，不是领域公认标准。','',
        '若某项失败，只交付探索性对照，不把它包装为已控制好冲突的正式E1。集合不会依据验证结果重选。留出的是配置，不是独立算法家族。','',
        '## 解释边界与潜在混杂','',
        '- 候选池主要是递归调度/门控配置；分块候选未通过所有shape的严格状态检查。不能声称覆盖完整GDN算法空间。',
        '- 允许按shape分派，因此C2/C4接近0时，这批冲突可能仅需少数分支就能化解；此时不能直接期待专业Harness一定有优势。',
        '- D受重复/近似配置的权重影响；保存了2%量化并列排名、移除实现家族、留出配置和扩大候选池的敏感性结果。',
        '- 同shape数的low/high集合互不重叠，但2与8之间可能共享shape；不能视为四个独立随机样本。',
        '- 序列长度和序列数匹配只是工作负载尺度控制，基线优化空间只是单shape难度的代理；并未直接测量Agent单shape优化难度。',
        '- 只研究一个算子和一类合成数据分布；此处不能估计Harness相对优势或验证H1。',
        '- 最终对比仍需要明确初始实现、相同模型与预算、固定测评、重复运行。此次没有开启模型调用。','',
        '## 已固定的基线与证据','',
        '- 尺度匹配基线：FLA原生递归默认参数 BV=8、warps=1、融合门控。使用同一包装测试所有shape。',
        '- 每shape候选最小延迟只用于构造代理指标，不作为已知全局最优或SOTA。',
        '- protocol.json：范围、输入分布、测量与排除规则。',
        '- source-manifest.json：测量代码、FLA源码、包装和候选实例的SHA256。',
        '- records/discovery 与 records/validation：每候选每shape的检查、原始计时和GPU温度/频率。',
        '- analysis/matrix.json：共同正确候选的完整发现矩阵；analysis/proposed-sets.json：验证前冻结集合。',
        '- analysis/validated-sets.json：新种子、新计时、留出配置及家族敏感性结果。',
        '- task-packs/*/task.json：具体shape和来源；baseline.py：统一基线入口。任务包仅用于审阅，未挂接正式调度器。','']
    (ROOT/'E1任务构造报告.md').write_text('\n'.join(lines))
    for g in s['sets']:
        folder=ROOT/'task-packs'/g['id'];folder.mkdir(parents=True,exist_ok=True)
        task=dict(id=g['id'],operator=p['operator'],shapes=g['shapes'],dispatch_allowed=True,
            construction_status=s['status'],formal_agent_runs_started=False,
            baseline='rec_bv8_w1_fused',correctness=p['correctness'],source='synthetic_equal_length',
            evaluator_command=f"python code/evaluate_task.py --task {g['id']} --candidate task-packs/{g['id']}/baseline.py --seeds 23,29 --output qualification/{g['id']}-pack-smoke.json",
            note='Construction manifest only; formal harness/model/budget not launched or implied.')
        (folder/'task.json').write_text(json.dumps(task,indent=2))
        (folder/'baseline.py').write_text("from candidates import make\nrun = make({'family':'recurrent_fused','bv':8,'warps':1,'fused':True})\n")
    # A standalone, sortable/readable evidence page; no external resources or server.
    h=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>E1 任务构造</title>',
       '<style>body{font:16px system-ui;max-width:1300px;margin:40px auto;padding:20px;color:#203040}table{border-collapse:collapse;font-size:13px}th,td{padding:7px;border:1px solid #ccd5dd;text-align:right}th{position:sticky;top:0;background:#edf2f5}a{color:#126596}.scroll{overflow:auto;max-height:650px}h1{font-size:28px}.note{background:#eef3f7;padding:16px;line-height:1.7}td:first-child{text-align:left;white-space:nowrap}</style>',
       '<h1>E1：候选性能矩阵与任务集合</h1>',
       '<p class="note">仅任务构造，无正式 Agent 对比。32个合成GDN shape。单位：微秒。颜色表示相对同shape最优候选的慢速程度，越深越慢。单元格链接到原始正确性与计时记录。</p>',
       '<p>状态：'+html.escape(s['status'])+' · <a href="E1任务构造报告.md">完整报告</a> · <a href="analysis/validated-sets.json">验证结果</a></p>',
       '<h2>任务集合（独立验证）</h2><table><tr><th>集合</th><th>shape数</th><th>D</th><th>1实现损失</th><th>2实现损失</th><th>4实现损失</th></tr>']
    for g in s['sets']:
        a=g['validation']['discovery_pool']
        h.append('<tr><td><a href="task-packs/'+g['id']+'/task.json">'+g['id']+'</a></td><td>'+str(g['count'])+'</td><td>'+f"{a['D']:.3f}"+'</td>'+''.join('<td>'+f"{(a['portfolio'][str(k)]['geometric_slowdown']-1)*100:.2f}%"+'</td>' for k in (1,2,4))+'</tr>')
    h+=['</table><h2>31候选扫描中共同通过者的发现矩阵</h2><div class="scroll"><table><thead><tr><th>候选 / shape</th>']
    h += ['<th>'+html.escape(x.replace('gdn_',''))+'</th>' for x in ids];h+=['</tr></thead><tbody>']
    for i,c in enumerate(configs):
        h.append('<tr><td><a href="candidates/'+c['id']+'.py">'+c['id']+'</a></td>')
        for j,sid in enumerate(ids):
            ratio=t[i,j]/t[:,j].min();light=97-min(42,math.log2(ratio)*12)
            h.append(f'<td style="background:hsl(205,65%,{light}%)" title="{ratio:.3f} × best"><a href="records/discovery/{sid}/{c["id"]}.json">{t[i,j]:.2f}</a></td>')
        h.append('</tr>')
    h+=['</tbody></table></div><p>原始失败也保存在 records；上述矩阵排除了在某些shape上失败的候选，绝不以无限延迟代替错误。</p></html>']
    (ROOT/'E1任务构造.html').write_text(''.join(h))
    print('Report and task packs generated:',ROOT)

if __name__=='__main__':main()
