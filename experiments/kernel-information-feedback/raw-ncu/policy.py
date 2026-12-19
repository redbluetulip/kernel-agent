"""Pure, model-free definitions of the information intervention and continuation."""
import csv,io,json,math,re
ARMS=('feedback_only','raw_metrics','grouped_metrics')
METRIC_FIELDS=('row_id','launch_id','kernel','section','metric','unit','value')
SECTIONS=('SpeedOfLight','LaunchStats','Occupancy','SchedulerStats','WarpStateStats','MemoryWorkloadAnalysis')

def canonical_metrics(text):
    """Whitelist metric columns. Never expose NCU rule prose or speedup advice."""
    header=None;records=[]
    for row in csv.reader(io.StringIO(text.lstrip('\ufeff'))):
        if 'Metric Name' in row and 'Metric Value' in row:
            header=row;continue
        if header is None:continue
        # Real NCU CSV omits trailing rule/advice columns on numeric rows.
        # Require all measurement columns, but not the unused advisory tail.
        required=('ID','Kernel Name','Section Name','Metric Name','Metric Unit','Metric Value')
        if any(key not in header for key in required):continue
        if len(row)<=max(header.index(key) for key in required) or len(row)>len(header):continue
        source=dict(zip(header,row));metric=source.get('Metric Name','').strip()
        if not metric or metric.lower() in ('rule name','nan','n/a'):continue
        value=source.get('Metric Value','').strip()
        # Numeric NCU metrics and launch dimensions only. No interpretation text.
        if not re.fullmatch(r'[+\-\d.,eE%\s]*|N/A|nan|inf|-inf',value):continue
        records.append({'row_id':f'row-{len(records)+1:06d}','launch_id':source.get('ID',''),'kernel':source.get('Kernel Name',''),
            'section':source.get('Section Name',''),'metric':metric,'unit':source.get('Metric Unit',''),'value':value})
    if header is None:raise ValueError('NCU metric CSV header not found')
    return sorted(records,key=lambda r:tuple(r[k] for k in METRIC_FIELDS))

def raw_packet(records):
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=METRIC_FIELDS,lineterminator='\n');writer.writeheader();writer.writerows(records)
    return stream.getvalue()

def grouped_packet(records):
    groups={}
    for row in records:
        key=(row['launch_id'],row['kernel'],row['section'])
        groups.setdefault(key,[]).append({k:row[k] for k in ('row_id','metric','unit','value')})
    return [{'launch_id':key[0],'kernel':key[1],'section':key[2],'metrics':value} for key,value in sorted(groups.items())]

def flatten_grouped(groups):
    rows=[]
    for group in groups:
        for metric in group['metrics']:rows.append({**{k:group[k] for k in ('launch_id','kernel','section')},**metric})
    return sorted(rows,key=lambda r:tuple(r[k] for k in METRIC_FIELDS))

def sanitize_diagnostic(value):
    text=str(value)
    text=re.sub(r'(?im)(authorization\s*:\s*)[^\r\n]+',r'\1[REDACTED]',text)
    text=re.sub(r'(?im)(api[_-]?key\s*[=:]\s*|access[_-]?token\s*[=:]\s*)\S+',r'\1[REDACTED]',text)
    text=re.sub(r'\bsk-[A-Za-z0-9_-]{12,}', '[REDACTED]',text)
    text=re.sub(r'(?i)[A-Z]:[\\/][^\s\"\']+', '[private-path]',text)
    text=re.sub(r'/(?:home|mnt|root|tmp)/[^\s\"\']+', '[private-path]',text)
    return text[-12000:]

def information_packet(arm,records,status):
    assert arm in ARMS
    common={'profile_status':status,'collection_policy':'same collection policy in all arms; up to 64 launches; no NCU recommendations'}
    if arm=='feedback_only':return {**common,'format':'withheld','data':None}
    if arm=='raw_metrics':return {**common,'format':'csv','data':raw_packet(records)}
    return {**common,'format':'grouped_json','data':grouped_packet(records)}

def public_evaluation(result):
    """No paths, private metadata, baseline source, oracle, or hidden input seed."""
    public={k:result[k] for k in ('id','source_sha256','all_pass','speedup','min_shape_speedup') if k in result}
    public['shapes']={}
    for shape,row in result.get('shapes',{}).items():
        detail={k:row[k] for k in ('all_pass','speedup') if k in row}
        for who in ('candidate','reference'):
            if who in row:detail[who+'_median_us']=row[who].get('median_us')
        detail['checks']=[{'all_pass':c.get('all_pass',False),'inputs_unchanged':c.get('inputs_unchanged'),
            'outputs':[{k:o[k] for k in ('pass','max_abs_error','atol','rtol') if k in o} for o in c.get('outputs',[])]} for c in row.get('checks',[])]
        public['shapes'][shape]=detail
    if result.get('returncode',0)!=0:
        public['execution_status']='candidate_execution_failed'
        if result.get('error_kind')=='candidate_execution':public['diagnostic']=sanitize_diagnostic(result.get('error','Execution failed; consult candidate implementation.'))
    return public

def next_action(*,active_seconds,tokens,wall_seconds,limits,no_progress_turns,turn_status):
    # 1.2x attainment is deliberately absent: this is fixed-resource optimization.
    if active_seconds>=limits['active_seconds']:return 'active_time_cap'
    if tokens>=limits['budget_tokens']:return 'token_cap'
    if wall_seconds>=limits['wall_seconds']:return 'wall_cap'
    if turn_status not in ('completed',None):return 'infrastructure_or_model_failure'
    if no_progress_turns>=3:return 'stalled_three_turns'
    return 'continue_same_session'

def continuation(active_seconds,tokens,limits):
    remaining=max(0,limits['active_seconds']-active_seconds)
    budget=max(0,limits['budget_tokens']-tokens)
    return ('The optimization budget remains active. Continue improving the same implementation in this session; '
        'use the fixed evaluator to test your changes. A previous final answer or reaching 1.2x does not end this study. '
        'You choose the next experiment. Keep your selected implementation in candidate/. '
        f'Remaining active time: {remaining:.0f} seconds; remaining uncached-input-plus-output token budget: {budget:.0f}. '
        'This controller message supplies no kernel-specific optimization advice.')
