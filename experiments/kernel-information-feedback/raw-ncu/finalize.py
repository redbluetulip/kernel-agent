"""Independent final validation, deliberately separate from model feedback."""
from pathlib import Path
import argparse,json,random,sys,statistics,subprocess,time
from runner import ROOT,read,write,launch_gates

def main():
    p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');p.add_argument('--phase',choices=['pilot','all'],default='pilot');a=p.parse_args()
    if not a.execute:print('Preparation only. No GPU evaluation requested.');return
    config=launch_gates(ROOT)
    import fcntl
    sys.path.insert(0,str(ROOT.parents[1]/'justgoal-fixed-eval'))
    from process_control import run_group
    jobs=[j for j in config['jobs'] if a.phase=='all' or j['id'] in config['pilot_job_ids']]
    if any(not (ROOT/'runs'/j['id']/'final.json').exists() for j in jobs):raise RuntimeError('All scheduled sessions must end before joint validation; inspect failures first')
    rng=random.Random(config['randomization_seed']+900);schedule=[]
    for repeat in range(3):
        batch=[]
        for job in jobs:
            for role in config['validation']['candidates']:
                source=ROOT/'runs'/job['id']/'selection'/role/'candidate.py'
                batch.append({'job':job['id'],'role':role,'rep':repeat,'task':job['task'],'shape':job['shape'],'source':str(source),'missing_candidate':not source.exists()})
        rng.shuffle(batch);schedule+=batch
    schedule_file=ROOT/'final-validation'/f'{a.phase}-schedule.json'
    if schedule_file.exists() and read(schedule_file)!=schedule:raise RuntimeError('Validation schedule changed')
    write(schedule_file,schedule)
    for item in schedule:
        folder=ROOT/'final-validation'/item['job']/item['role']/str(item['rep']);folder.mkdir(parents=True,exist_ok=True)
        if (folder/'result.json').exists():continue
        if item['missing_candidate']:
            write(folder/'result.json',{'all_pass':False,'candidate_missing':True});continue
        command=[sys.executable,str(ROOT.parents[1]/'justgoal-fixed-eval/evaluate.py'),'--task',item['task'],'--shapes',item['shape'],'--candidate',item['source'],'--seeds',','.join(map(str,config['validation']['seeds'])),'--output',str(folder/'result.json')]
        with Path(config['global_gpu_lock']).open('a') as lock,(folder/'process.log').open('w') as log:
            fcntl.flock(lock,fcntl.LOCK_EX);rc=run_group(command,stdout=log,stderr=log,timeout=600)
        if rc or not (folder/'result.json').exists():write(folder/'result.json',{'all_pass':False,'returncode':rc,'failure_classification_required':True})
    write(ROOT/'final-validation'/f'{a.phase}-complete.json',{'finished_at':time.time(),'measurement_runs':len(schedule),'feedback_to_model':False})
    print(json.dumps({'validation_complete':True,'measurement_runs':len(schedule)}))
if __name__=='__main__':main()
