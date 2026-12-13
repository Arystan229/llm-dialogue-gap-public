"""Replay frozen Qwen messages. Local Ollama only; no paid external API."""
import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import time
import urllib.request
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
MODELS = {'llama': 'llama3.1:8b-instruct-q4_K_M', 'gemma': 'gemma3:4b-it-q4_K_M'}
PROTOCOL = 'crossmodel_local_v1_2026-10-23'
STRATEGIES = ['zero_shot_direct', 'zero_shot_cot', 'few_shot_direct', 'few_shot_cot']
HOST = 'http://127.0.0.1:11434'
OUTCOME_POLICY = 'fixed_budget_1024_truncation_failure_amendment_2026-10-23'
ACCEPTED_STATUSES = ('ok', 'truncated')

def scored_row(row):
    result = dict(row, raw_correct=row.get('correct'), outcome_policy=OUTCOME_POLICY)
    if row['status']=='truncated':
        result['correct']=False
    return result

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

def stamp():
    return datetime.now(timezone.utc).isoformat()

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)

def csv_save(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    temp = Path(str(path)+'.tmp')
    with temp.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)

def api(route, payload=None, timeout=900):
    body = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(HOST+'/api/'+route, data=body,
                                     headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except Exception as exc:
        save(ROOT/'api_errors'/f'{time.time_ns()}.json',dict(
            route=route,model=(payload or {}).get('model'),type=type(exc).__name__,
            message=str(exc),utc=stamp()))
        raise

def load_baseline():
    hashes = read(ROOT/'baseline_hashes.json')
    for name, expected in hashes.items():
        if sha(ROOT/'baseline'/name) != expected:
            raise RuntimeError('Baseline file changed: '+name)
    manifest = read(ROOT/'baseline/manifest.json')
    evaluator_path = ROOT/'baseline/experiment_v4_fixed.py'
    if sha(evaluator_path) != manifest['code_hash']:
        raise RuntimeError('Original evaluator hash does not match Qwen manifest')
    spec = importlib.util.spec_from_file_location('frozen_qwen_evaluator', evaluator_path)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    jobs = read(ROOT/'baseline/prompts.json')
    expected = {(str(i), s, t) for i in range(30) for s in STRATEGIES for t in ('isolated','dialogue')}
    actual = {(str(j['task_id']),j['prompting_strategy'],j['setting']) for j in jobs}
    if len(jobs)!=240 or actual!=expected:
        raise RuntimeError('Expected exactly 30 x 4 x 2 frozen jobs')
    for job in jobs:
        source = {k:v for k,v in job.items() if k!='run_id'}
        if evaluator.digest(source)!=job['run_id']:
            raise RuntimeError('Changed frozen prompt: '+job['run_id'])
    with (ROOT/'baseline/master_qwen.csv').open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows)!=240 or {r['run_id'] for r in rows}!={j['run_id'] for j in jobs}:
        raise RuntimeError('Qwen CSV does not match frozen prompts')
    for row in rows:
        pred, method, note = evaluator.extract_number(row['full_response'])
        correct = evaluator.is_correct(pred, row['ground_truth'])
        if str(correct).lower()!=row['correct'].lower() or row['status']!='ok' or row['thinking_response']:
            raise RuntimeError('Qwen evaluator/CSV mismatch: '+row['run_id'])
    return jobs, manifest, evaluator

def current_config(key, baseline):
    model = MODELS[key]
    version = api('version',timeout=15)
    if version.get('version') != baseline['ollama_version']['version']:
        raise RuntimeError('Use pinned Ollama '+baseline['ollama_version']['version']+'; got '+str(version))
    info = api('show',{'model':model},timeout=30)
    if 'thinking' in info.get('capabilities',[]):
        raise RuntimeError('Unexpected thinking capability. Inspect before running this protocol.')
    if info.get('details',{}).get('quantization_level')!='Q4_K_M':
        raise RuntimeError('Expected Q4_K_M')
    tags = api('tags',timeout=30)['models']
    listed = next((m for m in tags if m.get('name')==model or m.get('model')==model),None)
    if not listed:
        raise RuntimeError('Model not installed: '+model)
    return dict(protocol=PROTOCOL, model=model, model_digest=listed['digest'],
                outcome_policy=OUTCOME_POLICY,
                options=baseline['options'], think_parameter='omitted: ordinary instruct model',
                ollama_version=version, python_version=platform.python_version(),
                code_sha256=sha(__file__), baseline_hashes=read(ROOT/'baseline_hashes.json'),
                model_template=info.get('template'), model_parameters=info.get('parameters'),
                model_details=info.get('details'), model_capabilities=info.get('capabilities'),
                model_info=info.get('model_info'),
                evaluation=baseline['evaluation'],
                system_role_note=('Native Gemma template serializes system content as a user turn; '
                                  'all original message contents and order are preserved.' if key=='gemma'
                                  else 'Native Llama template; original contents and roles are preserved.'),
                limitations=['Different tokenizers, model sizes, training, and native chat templates.',
                             'Same token limits do not imply same text length or compute budget.',
                             'One generation per condition; non-random first 30 tasks; fixed seed.'])

def freeze_config(key, baseline):
    folder=ROOT/'runs'/key
    folder.mkdir(parents=True,exist_ok=True)
    config=current_config(key,baseline)
    path=folder/'manifest.json'
    if path.exists():
        stored=read(path)
        if (isinstance(stored.get('model_parameters'),str) and isinstance(config.get('model_parameters'),str)
                and stored['model_parameters']!=config['model_parameters']
                and Counter(stored['model_parameters'].splitlines())==Counter(config['model_parameters'].splitlines())):
            save(folder/'environment_history'/f'parameter_order_{time.time_ns()}.json',dict(
                reason='Equivalent ordering of parameter lines',observed=config['model_parameters'],
                frozen=stored['model_parameters'],utc=stamp()))
            config['model_parameters']=stored['model_parameters']
        if stored!=config:
            raise RuntimeError('Configuration changed. Do not mix runs; compare saved manifest before proceeding.')
    else:
        save(path,config)
    return folder,config

def classify(response, job, evaluator, config, elapsed):
    message=response.get('message',{})
    content=message.get('content') or ''
    thinking=message.get('thinking') or ''
    pred,method,note=evaluator.extract_number(content)
    reason=response.get('done_reason')
    status='ok'
    if response.get('model')!=config['model']: status='model_mismatch'
    elif thinking or '<think>' in content or '</think>' in content: status='unexpected_thinking'
    elif response.get('done') is not True or reason not in ('stop','length'): status='unexpected_stop'
    elif (response.get('prompt_eval_count') or 0)>=config['options']['num_ctx']-config['options']['num_predict']:
        status='context_review'
    elif reason=='length': status='truncated'
    return dict(run_id=job['run_id'], task_id=str(job['task_id']),model=config['model'],
                model_digest=config['model_digest'],setting=job['setting'],
                prompting_strategy=job['prompting_strategy'],ground_truth=job['ground_truth'],
                parsed_answer=pred, correct=evaluator.is_correct(pred,job['ground_truth']) if status=='ok' else None,
                parser_method=method,parser_note=note,full_response=content,thinking_response=thinking,
                status=status,needs_review=status!='ok' or method!='boxed' or bool(note),
                seconds=elapsed,prompt_tokens=response.get('prompt_eval_count'),
                output_tokens=response.get('eval_count'),done_reason=reason,
                temperature=config['options']['temperature'],seed=config['options']['seed'],
                context_window=config['options']['num_ctx'],max_output_tokens=config['options']['num_predict'],
                prompt_version=PROTOCOL,utc=stamp())

def export(folder,jobs):
    rows=[]
    for job in jobs:
        p=folder/'responses'/(job['run_id']+'.json')
        if p.exists(): rows.append(scored_row(read(p)['row']))
    status=dict(planned=len(jobs),saved=len(rows),missing=len(jobs)-len(rows),
                truncated=sum(r['status']=='truncated' for r in rows),
                blocked=sum(r['status'] not in ACCEPTED_STATUSES for r in rows),
                generation_complete=len(rows)==len(jobs) and all(r['status'] in ACCEPTED_STATUSES for r in rows),
                outcome_policy=OUTCOME_POLICY,
                manual_review_required=True)
    csv_save(folder/'master.csv',rows)
    save(folder/'status.json',status)
    return status

def prepare(key):
    jobs,base,evaluator=load_baseline()
    folder,config=freeze_config(key,base)
    # No research tasks or reference answers in this access test.
    probes=[
        [{'role':'system','content':'You answer simple arithmetic questions.'},
         {'role':'user','content':'What is 2 + 2? Reply with only the number.'}],
        [{'role':'system','content':'You answer simple arithmetic questions.'},
         {'role':'assistant','content':'Hello, how can I help?'},
         {'role':'user','content':'I have two apples.'},
         {'role':'assistant','content':'[Assistant Action]: Checking inventory.'},
         {'role':'user','content':'[Database Search Result]: {"additional_apples": 2}'},
         {'role':'assistant','content':'There are two additional apples.'},
         {'role':'user','content':'How many apples in total? Reply with only the number.'}]]
    observations=[]
    for index,messages in enumerate(probes):
        request=dict(model=config['model'],messages=messages,stream=False,
                     options={**config['options'],'num_predict':128},keep_alive='5m')
        result=api('chat',request)
        save(folder/'technical'/f'probe_{index}_{time.time_ns()}.json',dict(request=request,response=result,utc=stamp()))
        if result.get('done_reason')!='stop' or result.get('message',{}).get('thinking'):
            raise RuntimeError('Technical test did not finish normally; see technical logs.')
        if '<think>' in result.get('message',{}).get('content',''):
            raise RuntimeError('Unexpected thinking markers')
        # Do not select models by their accuracy on these tests.
        observations.append(result.get('message',{}).get('content',''))
    loaded=api('ps',timeout=20)
    live=next((m for m in loaded.get('models',[]) if m.get('name')==config['model'] or m.get('model')==config['model']),None)
    if not live or live.get('context_length')!=8192 or not live.get('size_vram',0):
        raise RuntimeError('GPU/context check failed; inspect ollama ps: '+str(loaded))
    save(folder/'technical_pass.json',dict(config_hash=digest(config),utc=stamp(),running_model=live))
    print('Technical access and context checks passed:',config['model'],flush=True)
    print('Probe responses (not benchmark results):',observations,flush=True)
    print('Frozen messages:',len(jobs),'Output folder:',folder,flush=True)
    api('generate',{'model':config['model'],'keep_alive':0})

def run(key,max_new):
    if not 1<=max_new<=240: raise ValueError('max-new must be 1..240')
    jobs,base,evaluator=load_baseline()
    folder,config=freeze_config(key,base)
    if not (folder/'technical_pass.json').exists() or read(folder/'technical_pass.json')['config_hash']!=digest(config):
        raise RuntimeError('Run prepare first for this exact configuration')
    for job in jobs:
        path=folder/'responses'/(job['run_id']+'.json')
        if path.exists() and read(path)['row']['status'] not in ACCEPTED_STATUSES:
            raise RuntimeError('Saved non-complete response requires review: '+str(path))
    saved=0
    try:
        for job in jobs:
            path=folder/'responses'/(job['run_id']+'.json')
            if path.exists(): continue
            if saved>=max_new: break
            pending=folder/'pending.json'
            if pending.exists():
                previous=read(pending)
                save(folder/'recovery'/f'{time.time_ns()}.json',dict(previous=previous,
                    note='Previous request has no saved response; retry after interrupted session. No response was selected by accuracy.',utc=stamp()))
            request=dict(model=config['model'],messages=job['messages'],options=config['options'],stream=False,keep_alive='5m')
            save(pending,dict(run_id=job['run_id'],request=request,utc=stamp()))
            started=time.monotonic()
            try:
                response=api('chat',request)
                row=classify(response,job,evaluator,config,time.monotonic()-started)
            except Exception as exc:
                save(folder/'errors'/f'{time.time_ns()}.json',dict(run_id=job['run_id'],type=type(exc).__name__,message=str(exc),utc=stamp()))
                print('Request failed. Already saved answers remain in Drive.',flush=True)
                raise
            save(path,dict(row=row,request=request,response=response))
            pending.unlink(missing_ok=True)
            saved+=1
            state=export(folder,jobs)
            print(f"{key}: {state['saved']}/240 | task {job['task_id']} | {job['prompting_strategy']} | {job['setting']} | {row['status']} | {row['seconds']:.1f}s",flush=True)
            if row['status'] not in ACCEPTED_STATUSES:
                raise RuntimeError('Stopped for review; do not delete/retry this response to improve accuracy.')
    finally:
        state=export(folder,jobs)
        print('Status:',state,flush=True)
        try: api('generate',{'model':config['model'],'keep_alive':0},timeout=30)
        except Exception: pass

def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['audit','prepare','run'])
    p.add_argument('--model',choices=MODELS)
    p.add_argument('--max-new',type=int,default=40)
    args=p.parse_args()
    if args.command=='audit':
        jobs,base,_=load_baseline()
        print('PASS: 240 frozen prompts; original evaluator hash; Qwen CSV matches evaluation.')
        print('Options:',base['options'])
    else:
        if not args.model: p.error('--model is required')
        if args.command=='prepare': prepare(args.model)
        else: run(args.model,args.max_new)

if __name__=='__main__':
    main()
