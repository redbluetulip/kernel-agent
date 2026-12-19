const fs=require('fs'),path=require('path');
const roots=[['batch1','/path/to/project/analysis/luna-medium-20261021/batch1'],['batch2','/path/to/project/analysis/luna-medium-20261021/batch2'],['remaining24','/path/to/project/experiments/luna-medium-remaining-20261022-retry1/remote-final-20261022']];
const read=p=>JSON.parse(fs.readFileSync(p,'utf8').replace(/^\uFEFF/,''));
const out=[];
for(const [batch,root] of roots){for(const c of read(path.join(root,'comparison.json')).rows){
 const r=read(path.join(root,'runs',c.method,c.operator,'result.json'));
 const row={batch,operator:c.operator,method:c.method,status:c.status,source:path.join(root,'runs',c.method,c.operator,'result.json'),selected_source:c.selected_source,selected_score:c.selected_official_score,baseline_score:c.baseline_official_score};
 if(c.method==='simple_loop'){
  row.evaluated_trials=(r.trials||[]).filter(t=>t.evaluation).length;
  row.trials=(r.trials||[]).map(t=>({trial:t.trial,pass:t.evaluation?.result?.all_pass,score:t.evaluation?.result?.performance_score,kept:t.keep_as_best,status:t.status,hash:t.evaluation?.kernel_sha256}));
  const match=(c.selected_source||'').match(/t0?(\d+)$/);row.selected_trial=match?Number(match[1]):null;
 }else{
  const ep=r.episodes?.[0];row.episode_status=ep?.attempt?.status;row.accepted=ep?.attempt?.accepted;row.summary=ep?.attempt?.summary;
  const jp=path.join(root,'runs',c.method,c.operator,`kernel_opt_${c.operator}_triton_a800`,'.atrex_long_horizon/episodes/e0001/episode_runtime/journal.json');
  if(fs.existsSync(jp)){const j=read(jp);row.journal_source=jp;row.selected_experiment_index=j.outcome?.selected_experiment_index;row.experiments=j.experiments;row.selected_trial=row.accepted?j.outcome?.selected_experiment_index:null;row.candidate_trial_records=j.experiments.filter(x=>/^fast trial [123]:/i.test(x.name)).length;const ev=path.join(path.dirname(jp),'evaluations.jsonl');if(fs.existsSync(ev)){row.evaluation_ledger_entries=fs.readFileSync(ev,'utf8').trim().split(/\r?\n/).filter(Boolean).length;}}
 }
 out.push(row);
 console.log(JSON.stringify(c.method==='simple_loop'?row:{...row,experiments:row.experiments?.map(x=>({name:x.name,decision:x.decision,evidence:x.evidence,evaluation:x.evaluation})),summary:row.summary}));
}}
fs.writeFileSync(path.join(__dirname,'remote-rounds-audit.json'),JSON.stringify(out,null,2));
const dest='/path/to/project/analysis/remote-round-audit-20261028';fs.mkdirSync(dest,{recursive:true});
fs.writeFileSync(path.join(dest,'rounds.json'),JSON.stringify(out,null,2));fs.copyFileSync(__filename,path.join(dest,path.basename(__filename)));
const methods=['atrex_fast','simple_loop'];const summaries={};
for(const m of methods){const rows=out.filter(x=>x.method===m);summaries[m]={tasks:rows.length,blocked_v0:rows.filter(x=>x.status==='blocked_v0').length,pretrial_blocked:rows.filter(x=>x.episode_status==='blocked').length,three_trials:rows.filter(x=>(m==='atrex_fast'?x.candidate_trial_records:x.evaluated_trials)===3).length,two_trials:rows.filter(x=>(m==='atrex_fast'?x.candidate_trial_records:x.evaluated_trials)===2).length,trial_attempts:rows.reduce((s,x)=>s+(m==='atrex_fast'?x.candidate_trial_records||0:x.evaluated_trials),0),selected_distribution:[1,2,3].map(n=>rows.filter(x=>x.selected_trial===n).length),selected_tasks:rows.filter(x=>x.selected_trial).length,first_round_operators:rows.filter(x=>x.selected_trial===1).map(x=>x.operator)};}
let md='# 远端 A800 实验：轮数与首轮最佳审计\n\n审计日期：2026-10-28。范围：2026-10-21 首批3算子＋第二批3算子＋2026-10-22剩余24算子的 retry1 最终同步。总计30算子、2方法、每条件1次运行。排除本机4060完整版实验；断网的原始 remaining 批次不作为独立重复样本。\n\n';
md+='## 实际设定\n\n模型 GPT-6 Luna / medium，Triton 为声明框架，leaderboard 模式，NCU计数器不可用，额外评审关闭。每算子每方法计划3次候选；Atrex fast 在一个episode内完成3个trial，产物统一记录为V1。Simple在同一session中最多3个生成—评测turn，每次返回反馈并保留最佳。不是3次独立重复运行，也不是先采样3份再同时评测。\n\nV0是原始参考，不计为第一轮生成；Atrex V1不等于trial1。候选trial可能包含多次工具调用及编辑。\n\n';
md+='## 核对后的数量\n\n|方法|完整3轮任务|完成2轮任务|候选trial尝试/评测记录|最终候选来自第1/2/3轮|保留新候选的任务数|\n|---|---:|---:|---:|---|---:|\n';
for(const m of methods){const s=summaries[m];md+=`|${m}|${s.three_trials}|${s.two_trials}|${s.trial_attempts}|${s.selected_distribution.join(' / ')}|${s.selected_tasks}|\n`;}
md+='\nAtrex的69是fast trial账本中的尝试数，不等于69个成功有效计时：例如fused_qk_rmsnorm trial1存在输出传输不可用。Simple的77是已记入结果的评测轮次，失败评测同样计入。Atrex另外存在验证调用，因此不能把这些数当成所有GPU作业总数。\n\n';
md+='两组各4个算子在V0阶段阻塞：fp8_blockscale_fused_moe、per_token_group_quant_fp8、topk_filter、unified_attention。Atrex另有3个在trial1前阻塞：fp8_dynamic_per_token_quant、fused_moe、fused_qkv_rope。Simple l2_norm只完成2轮，当前保留第2轮，未完成规定的第3轮。\n\n';
md+='## 首轮最佳的定义与比例\n\n按当时官方performance_score及实际接受/保留记录，统计最终所选候选源自哪个trial；不以延迟几何平均值重新选优，也不把V0回退计作首轮成功。Atrex以journal.outcome.selected_experiment_index且外层accepted=true为准，Simple以result/comparison选中目录及逐trial结果为准。这里不是对源码首现、显著提升或严格合规的统计。\n\n';
for(const m of methods){const s=summaries[m];md+=`- ${m}：首轮 ${s.selected_distribution[0]} / 已保留候选 ${s.selected_tasks} = ${(100*s.selected_distribution[0]/s.selected_tasks).toFixed(1)}%；算子：${s.first_round_operators.join('、')}。\n`;}
md+='\nSimple的22个保留候选包含未完整跑满的l2_norm；若仅保留完整三轮且选出候选的任务，则为3/21=14.3%。Atrex为5/20=25.0%。若分母改为所有有候选尝试的任务，分别为5/23=21.7%、3/26=11.5%，不是同一个统计问题。两组任务集合不同，不据此判断谁更强。\n\n';
md+='Atrex moe_count_and_sort内部选trial1，但外层以最终kernel/manifest缺少完整通过的评测证据为由拒绝，所以不计入5个首轮保留结果。若只数内部提名，首轮是6个，需要与最终接受区分。\n\n';
md+='## 逐算子结果\n\n“原始V0”表示未保留新候选，“启动阻塞”也保留原始代码，但没有开始候选搜索。\n\n|算子|Atrex候选轮数|Atrex最终来源|Simple评测轮数|Simple最终来源|\n|---|---:|---|---:|---|\n';
function source(r){if(r.status==='blocked_v0')return 'V0阶段阻塞';if(r.episode_status==='blocked')return '启动阻塞';if(r.selected_trial)return `第${r.selected_trial}轮`+(r.status==='incomplete'?'（未跑满）':'');return '原始V0';}
for(const op of [...new Set(out.map(x=>x.operator))]){const a=out.find(x=>x.operator===op&&x.method==='atrex_fast'),s=out.find(x=>x.operator===op&&x.method==='simple_loop');md+=`|${op}|${a.candidate_trial_records||0}|${source(a)}|${s.evaluated_trials}|${source(s)}|\n`;}
md+='\n## 解释边界\n\n每条件仅1次运行，微小分差可能是噪声；一些记录存在PyTorch/框架调用，评测PASS不等于遵守“自写Triton”约束。attention_forward首轮候选的journal明确记录BF16 SDPA。本统计反映历史运行的实际选择，不宣称这些都是严格合规或全局最优的kernel。\n\n进程completed不等于完成了3轮候选，Atrex内部blocked/pivot必须单独查看。数据未重跑；未连接远端；没有恢复本机暂停实验。\n\n来源文件路径和每个trial证据保存在同目录rounds.json，复现脚本为audit_remote_rounds.cjs。\n';
fs.writeFileSync(path.join(dest,'远端实验轮数与首轮最佳.md'),md);fs.writeFileSync(path.join(dest,'summary.json'),JSON.stringify(summaries,null,2));console.log('SUMMARY '+JSON.stringify(summaries));
