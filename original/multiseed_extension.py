"""Additional seeds 43/44; original seed 42 is read-only. No external API keys."""
import argparse, collections, csv, hashlib, importlib.util, json, os, platform
from pathlib import Path
import statistics, sys, time, urllib.request
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
MODELS = {'qwen':'qwen3:4b-q4_K_M','llama':'llama3.1:8b-instruct-q4_K_M','gemma':'gemma3:4b-it-q4_K_M'}
SEEDS = (43,44)
RUNNER_HASH = 'db55f56431caad1530ded15d8a90df406cace50a29f1ed32217f9057fc98610e'
utc=lambda:datetime.now(timezone.utc).isoformat()
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def load():
    path=PROJECT/'run_experiment.py'
    if not path.exists() or sha(path)!=RUNNER_HASH:
        raise RuntimeError('Original updated run_experiment.py missing/changed. Do not overwrite it; inspect first.')
    spec=importlib.util.spec_from_file_location('frozen_seed42_runner',path)
    r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
    jobs,base,evaluator=r.load_baseline()
    return r,jobs,base,evaluator

def api(route,payload=None,timeout=900):
    request=urllib.request.Request('http://127.0.0.1:11434/api/'+route,
        data=None if payload is None else json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(request,timeout=timeout) as f:return json.load(f)
    except Exception as exc:
        save(ROOT/'api_errors'/f'{time.time_ns()}.json',dict(route=route,error=str(exc),utc=utc()))
        raise

def init():
    r,jobs,base,ev=load()
    paths=['run_experiment.py','baseline_hashes.json','baseline/manifest.json','baseline/prompts.json',
        'baseline/experiment_v4_fixed.py','baseline/master_qwen.csv','runs/llama/manifest.json',
        'runs/gemma/manifest.json','analysis/combined_master.csv']
    hashes={name:sha(PROJECT/name) for name in paths}
    old=list(csv.DictReader((PROJECT/'analysis/combined_master.csv').open(encoding='utf-8-sig',newline='')))
    expected={(m,j['run_id']) for m in MODELS.values() for j in jobs}
    if len(old)!=720 or {(x['model'],x['run_id']) for x in old}!=expected:
        raise RuntimeError('Expected the complete original 720 outcomes.')
    for row in old:
        if row['status'] not in r.ACCEPTED_STATUSES or int(row['seed'])!=42:raise RuntimeError('Invalid original outcome')
        pred,_,_=ev.extract_number(row['full_response'])
        expected_correct=row['status']=='ok' and ev.is_correct(pred,row['ground_truth'])
        if (row['correct'].lower()=='true')!=expected_correct:raise RuntimeError('Original scoring mismatch')
    protocol=dict(protocol='multiseed_extension_v1',seeds=[42,43,44],new_seeds=list(SEEDS),models=MODELS,
        planned_new=1440,planned_total=2160,n_distinct_tasks=30,source_hashes=hashes,
        extension_code_hash=sha(__file__),options_except_seed={k:v for k,v in base['options'].items() if k!='seed'},
        policy=r.OUTCOME_POLICY,selection='All tasks and conditions for every seed. No best-seed selection.',
        timing='Extension chosen after viewing seed 42 results. New seeds fixed before new generation.',
        interface='All new seeds use Ollama REST. Qwen think=False; Llama/Gemma omit think.',
        environment_policy='Ollama version, model digest, template and options fixed. Python version logged per invocation.',
        analysis='Report each seed, mean and sample SD across 3 seeds; do not treat repeated tasks as independent.')
    path=ROOT/'protocol.json'
    if path.exists():
        prior=read(path)
        if {k:v for k,v in prior.items() if k!='recorded_utc'}!=protocol:
            raise RuntimeError('Frozen extension or original source changed. Stop; do not overwrite results.')
    else:
        protocol['recorded_utc']=utc();save(path,protocol)
        for name in paths:
            dst=ROOT/'source_snapshot'/name;dst.parent.mkdir(parents=True,exist_ok=True)
            dst.write_bytes((PROJECT/name).read_bytes())
    for name,h in hashes.items():
        if sha(ROOT/'source_snapshot'/name)!=h:raise RuntimeError('Snapshot mismatch: '+name)
    return r,jobs,base,ev

def config(key,seed,base):
    if seed not in SEEDS:raise ValueError('Only additional seeds 43 and 44')
    model=MODELS[key]
    original=base if key=='qwen' else read(PROJECT/'runs'/key/'manifest.json')
    version=api('version',timeout=15)
    if version.get('version')!=base['ollama_version']['version']:raise RuntimeError('Require Ollama '+base['ollama_version']['version'])
    tags=api('tags',timeout=30)['models']
    installed=next((x for x in tags if x.get('model')==model or x.get('name')==model),None)
    if installed is None:raise RuntimeError('First download: ollama pull '+model)
    if installed['digest']!=original['model_digest']:raise RuntimeError('Model weights changed: '+model+'; do not mix versions')
    info=api('show',{'model':model},timeout=30)
    if info.get('details',{}).get('quantization_level')!='Q4_K_M':raise RuntimeError('Wrong quantization')
    if info.get('template')!=original['model_template']:raise RuntimeError('Native template changed: '+model)
    if key!='qwen':
        if 'thinking' in info.get('capabilities',[]):raise RuntimeError('Unexpected thinking capability')
        if collections.Counter(info.get('parameters','').splitlines())!=collections.Counter(original['model_parameters'].splitlines()):
            raise RuntimeError('Model defaults changed: '+model)
    result=dict(protocol='multiseed_extension_v1',model=model,model_digest=installed['digest'],
        options={**base['options'],'seed':seed},think=False if key=='qwen' else 'omitted',
        ollama_version=version,model_template=info.get('template'),
        extension_code_hash=sha(__file__),source_hashes=read(ROOT/'protocol.json')['source_hashes'])
    folder=ROOT/'runs'/f'seed_{seed}'/key
    target=folder/'manifest.json'
    if target.exists() and read(target)!=result:raise RuntimeError('Extension configuration changed')
    if not target.exists():save(target,result)
    save(folder/'environment'/f'{time.time_ns()}.json',dict(python=platform.python_version(),platform=platform.platform(),utc=utc(),model_info=info))
    return folder,result

def payload(conf,messages,probe=False):
    req=dict(model=conf['model'],messages=messages,stream=False,keep_alive='5m',
        options={**conf['options'],**({'num_predict':128} if probe else {})})
    if conf['think'] is False:req['think']=False
    return req

def prepare(key,seed):
    r,jobs,base,ev=init();folder,conf=config(key,seed,base)
    probes=[
        [{'role':'system','content':'You answer simple arithmetic questions.'},{'role':'user','content':'What is 2 + 2? Reply with only the number.'}],
        [{'role':'system','content':'You answer simple arithmetic questions.'},{'role':'assistant','content':'Hello.'},
         {'role':'user','content':'I have two apples.'},{'role':'assistant','content':'[Assistant Action]: Checking inventory.'},
         {'role':'user','content':'[Database Search Result]: {"additional_apples": 2}'},
         {'role':'assistant','content':'There are two additional apples.'},{'role':'user','content':'How many apples in total? Reply with only the number.'}]]
    try:
        for i,messages in enumerate(probes):
            req=payload(conf,messages,True);response=api('chat',req)
            save(folder/'technical'/f'{time.time_ns()}_{i}.json',dict(request=req,response=response))
            content=response.get('message',{}).get('content','')
            if response.get('model')!=conf['model'] or response.get('done') is not True or response.get('done_reason')!='stop' or response.get('message',{}).get('thinking') or '<think>' in content or '</think>' in content:
                raise RuntimeError('Technical test requires inspection; see technical folder')
            print(key,seed,'technical response:',repr(content),flush=True)
        live=next((x for x in api('ps',timeout=30).get('models',[]) if x.get('name')==conf['model'] or x.get('model')==conf['model']),None)
        if not live or live.get('context_length')!=8192 or not live.get('size_vram',0):raise RuntimeError('GPU/context check failed')
        save(folder/'technical_pass.json',dict(config_hash=r.digest(conf),utc=utc()))
    finally:
        api('generate',{'model':conf['model'],'keep_alive':0},timeout=30)

def run(key,seed,max_new):
    if not 1<=max_new<=240:raise ValueError('max-new must be 1..240')
    r,jobs,base,ev=init();folder,conf=config(key,seed,base)
    if not (folder/'technical_pass.json').exists() or read(folder/'technical_pass.json')['config_hash']!=r.digest(conf):raise RuntimeError('Run prepare for this model and seed first')
    for j in jobs:
        p=folder/'responses'/(j['run_id']+'.json')
        if p.exists():
            x=read(p)
            if x['request']!=payload(conf,j['messages']) or x['row']['status'] not in r.ACCEPTED_STATUSES:raise RuntimeError('Saved answer needs review: '+str(p))
            checked=r.classify(x['response'],j,ev,conf,x['row']['seconds'])
            if any(x['row'][k]!=checked[k] for k in checked if k!='utc'):raise RuntimeError('Stored evaluation changed')
    saved=0
    try:
        for j in jobs:
            p=folder/'responses'/(j['run_id']+'.json')
            if p.exists():continue
            if saved>=max_new:break
            pending=folder/'pending.json'
            if pending.exists():save(folder/'recovery'/f'{time.time_ns()}.json',dict(previous=read(pending),note='Retry after interruption without a saved response',utc=utc()))
            req=payload(conf,j['messages']);save(pending,dict(run_id=j['run_id'],request=req,utc=utc()))
            start=time.monotonic()
            try:response=api('chat',req)
            except Exception as exc:
                save(folder/'errors'/f'{time.time_ns()}.json',dict(run_id=j['run_id'],error=str(exc),utc=utc()));raise
            row=r.classify(response,j,ev,conf,time.monotonic()-start)
            save(p,dict(row=row,request=req,response=response));pending.unlink(missing_ok=True);saved+=1
            state=r.export(folder,jobs)
            print(f"{key} seed={seed}: {state['saved']}/240 | task {j['task_id']} | {j['prompting_strategy']} | {j['setting']} | {row['status']}",flush=True)
            if row['status'] not in r.ACCEPTED_STATUSES:raise RuntimeError('Saved response requires review; do not delete/retry')
    finally:
        print(r.export(folder,jobs),flush=True)
        try:api('generate',{'model':conf['model'],'keep_alive':0},timeout=30)
        except Exception:pass

def analyze():
    r,jobs,base,ev=init();allrows=list(csv.DictReader((ROOT/'source_snapshot/analysis/combined_master.csv').open(encoding='utf-8-sig',newline='')))
    for seed in SEEDS:
        for key in MODELS:
            folder=ROOT/'runs'/f'seed_{seed}'/key
            if not (folder/'manifest.json').exists():raise RuntimeError(f'Incomplete: {key} {seed}')
            conf=read(folder/'manifest.json')
            if conf['options']!={**base['options'],'seed':seed} or conf['model']!=MODELS[key]:raise RuntimeError('Manifest mismatch')
            for j in jobs:
                path=folder/'responses'/(j['run_id']+'.json')
                if not path.exists():raise RuntimeError(f'Incomplete: {key} {seed}; final summary withheld')
                x=read(path)
                if x['request']!=payload(conf,j['messages']):raise RuntimeError('Saved request mismatch')
                checked=r.classify(x['response'],j,ev,conf,x['row']['seconds'])
                if any(x['row'][k]!=checked[k] for k in checked if k!='utc'):raise RuntimeError('Saved row mismatch')
                if checked['status'] not in r.ACCEPTED_STATUSES:raise RuntimeError('Blocked outcome')
                allrows.append(r.scored_row(x['row']))
    assert len(allrows)==2160 and len({(x['model'],int(x['seed']),x['run_id']) for x in allrows})==2160
    metrics=[]
    for seed in (42,43,44):
        for key,model in MODELS.items():
            baseline_gap=None
            for strategy in r.STRATEGIES:
                rr=[x for x in allrows if x['model']==model and int(x['seed'])==seed and x['prompting_strategy']==strategy]
                mm=dict(model=model,seed=seed,prompting_strategy=strategy,n_tasks=30)
                for setting in ('isolated','dialogue'):
                    records=[x for x in rr if x['setting']==setting];assert len(records)==30
                    mm[setting+'_correct']=sum(str(x['correct']).lower()=='true' for x in records)
                    mm[setting+'_accuracy']=100*mm[setting+'_correct']/30
                    mm[setting+'_truncated']=sum(x['status']=='truncated' for x in records)
                mm['gap_pp']=mm['isolated_accuracy']-mm['dialogue_accuracy']
                if baseline_gap is None:baseline_gap=mm['gap_pp']
                mm['delta_gap_pp']=baseline_gap-mm['gap_pp'];metrics.append(mm)
    summary=[]
    for model in MODELS.values():
        for strategy in r.STRATEGIES:
            subset=[m for m in metrics if m['model']==model and m['prompting_strategy']==strategy]
            entry=dict(model=model,prompting_strategy=strategy,n_seeds=3,n_distinct_tasks=30)
            for field in ('isolated_accuracy','dialogue_accuracy','gap_pp','delta_gap_pp'):
                values=[m[field] for m in subset]
                entry[field+'_mean']=statistics.mean(values);entry[field+'_sd']=statistics.stdev(values)
                entry[field+'_min']=min(values);entry[field+'_max']=max(values)
            summary.append(entry)
    folder=ROOT/'analysis';folder.mkdir(exist_ok=True)
    for name,rr in [('combined_2160.csv',allrows),('metrics_by_seed.csv',metrics),('seed_summary.csv',summary)]:r.csv_save(folder/name,rr)
    save(folder/'status.json',dict(complete=True,responses=2160,seeds=[42,43,44],manual_review_required=True,
        note='SD is descriptive across 3 seeds, not a confidence interval. Only 30 distinct, nonrandom tasks.'))
    print('Saved:',folder,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['init','prepare','run','analyze'])
    p.add_argument('--model',choices=MODELS);p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--max-new',type=int,default=240)
    a=p.parse_args()
    if a.command=='init':init();print('Protocol recorded. Seed 42 unchanged. Planned new responses: 1440.')
    elif a.command=='analyze':analyze()
    else:
        if a.model is None or a.seed is None:p.error('--model and --seed required')
        if a.command=='prepare':prepare(a.model,a.seed)
        else:run(a.model,a.seed,a.max_new)

if __name__=='__main__':main()
