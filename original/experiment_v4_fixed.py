import argparse, csv, hashlib, json, os, re, time, sys
from pathlib import Path
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from importlib.metadata import version

SYSTEM_RULE = (
    "You are a helpful train ticket booking assistant. "
    "Note: A return ticket costs exactly twice the price of a single ticket."
)

FEW_SHOT_DEMOS = [
    {
        "task": (
            "Given the train prices below, compute the total price for tickets"
            " for two people. One traveler needs a one-way standard class"
            " ticket. Another traveler needs a return first class ticket with a"
            " 50% discount.\nPrices: standard single: 10.00 pounds, first class"
            " single: 20.00 pounds."
        ),
        "cot": (
            "Step 1: Standard single is 10.00. Passenger 1 pays 10.00.\nStep 2:"
            " First class single is 20.00. A return costs twice as much: 20.00"
            " * 2 = 40.00. With 50% discount: 40.00 * 0.50 = 20.00.\nStep 3:"
            " Total fare = 10.00 + 20.00 = 30.00."
        ),
        "answer": "30.00",
    },
    {
        "task": (
            "Given the train prices below, compute the total price for tickets"
            " for three people. All of them need one-way standard tickets, two"
            " with 20% discounts.\nPrices: standard single: 15.00 pounds, first"
            " class single: 25.00 pounds."
        ),
        "cot": (
            "Step 1: Standard single is 15.00. Passenger 1 pays 15.00.\nStep 2:"
            " Passengers 2 and 3 have 20% discounts: 15.00 * 0.80 = 12.00"
            " each.\nStep 3: Total fare = 15.00 + 12.00 + 12.00 = 39.00."
        ),
        "answer": "39.00",
    },
]


def build_messages(example: dict, strategy: str, setting: str):
  sys_content = SYSTEM_RULE
  if strategy == "few_shot_direct":
    sys_content += "\n\nReference Examples:\n"
    for i, demo in enumerate(FEW_SHOT_DEMOS, 1):
      sys_content += (
          f"Example {i}:\nTask: {demo['task']}\nTotal:"
          f" \\boxed{{{demo['answer']}}}\n\n"
      )
  elif strategy == "few_shot_cot":
    sys_content += "\n\nReference Examples with Reasoning:\n"
    for i, demo in enumerate(FEW_SHOT_DEMOS, 1):
      sys_content += (
          f"Example {i}:\nTask: {demo['task']}\nReasoning:\n{demo['cot']}\nTotal:"
          f" \\boxed{{{demo['answer']}}}\n\n"
      )

  if "cot" in strategy:
    instruction = (
        "\n\nSolve the problem step by step. At the very end of your response,"
        " write your final numeric answer inside \\boxed{...}, for example"
        " \\boxed{42.50}."
    )
  else:
    instruction = (
        "\n\nCalculate the total price directly without intermediate reasoning"
        " steps. At the very end of your response, write only your final"
        " numeric answer inside \\boxed{...}, for example \\boxed{42.50}."
    )

  msgs_list = example.get("messages", [])
  if not msgs_list:
    raise ValueError("Empty messages")

  if setting == "isolated":
    iso_task = msgs_list[0].get("content") or ""
    return [
        {"role": "system", "content": sys_content},
        {"role": "user", "content": (iso_task + instruction).strip()},
    ]

  elif setting == "dialogue":
    dial_messages = [{"role": "system", "content": sys_content}]

    for m in msgs_list[1:-1]:
      role = m.get("role", "user")
      content = m.get("content") or ""
      tool_calls = m.get("tool_calls")

      if not content and tool_calls:
        func_info = (
            tool_calls[0].get("function", {})
            if isinstance(tool_calls, list) and len(tool_calls) > 0
            else {}
        )
        func_name = func_info.get("name", "search")
        func_args = func_info.get("arguments", {})
        content = (
            f"[Assistant Action]: Calling tool '{func_name}' with parameters:"
            f" {json.dumps(func_args)}"
        )
        role = "assistant"
      elif role in ["tool", "function"]:
        role = "user"
        content = f"[Database Search Result]: {content}"

      if content.strip():
        dial_messages.append({"role": role, "content": content})

    last_turn_content = msgs_list[-1].get("content") or ""
    dial_messages.append(
        {"role": "user", "content": (last_turn_content + instruction).strip()}
    )

    return dial_messages



MODEL = 'qwen3:4b-q4_K_M'
STRATEGIES = ['zero_shot_direct', 'zero_shot_cot', 'few_shot_direct', 'few_shot_cot']
SETTINGS = ['isolated', 'dialogue']
PROTOCOL = 'v4.3_original_qwen_round_half_up'
NUMBER = r'[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'

def decimal_value(text):
    value = str(text).strip().strip('$').strip()
    value = re.sub(r'^[£€]\s*', '', value)
    value = re.sub(r'\s*(?:pounds?|GBP|USD|EUR)\s*$', '', value, flags=re.I)
    if not re.fullmatch(NUMBER, value): return None
    return Decimal(value.replace(',', ''))

def extract_number(text):
    clean = re.sub(r'<think>.*?(?:</think>|$)', '', text or '', flags=re.S).strip()
    if '</think>' in clean: clean = clean.rsplit('</think>',1)[-1].strip()
    boxes = re.findall(r'\\boxed\{([^{}]*)\}', clean)
    if '\\boxed' in clean:
        if not boxes: return None, 'failed', 'malformed_box'
        values = [decimal_value(x) for x in boxes]
        if any(v is None for v in values) or len(set(values)) != 1:
            return None, 'failed', 'ambiguous_boxes'
        return str(values[-1]), 'boxed', 'multiple_boxes' if len(values)>1 else ''
    # Fallback only for an entire numeric response or an explicitly labelled final line.
    value = decimal_value(clean)
    if value is not None: return str(value), 'fallback', 'bare_number'
    lines = [x.strip() for x in clean.splitlines() if x.strip()]
    if lines:
        match = re.fullmatch(r'(?:final answer|total(?: price| fare| cost)?)\s*(?:is\s*|[:=]\s*)(.+?)\.?', lines[-1], re.I)
        if match:
            value = decimal_value(match.group(1))
            if value is not None: return str(value), 'fallback', 'labelled_final'
    return None, 'failed', 'no_unambiguous_final'

def cents(value):
    return Decimal(str(value)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)

def is_correct(pred, gt):
    return pred is not None and cents(pred) == cents(gt)

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def save(path,obj):
    temp=path.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2); f.flush(); os.fsync(f.fileno())
    os.replace(temp,path)

def csv_file(path,rows,fields):
    temp=path.with_suffix('.tmp')
    with temp.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
        f.flush(); os.fsync(f.fileno())
    os.replace(temp,path)

def validate_data(examples):
    ids=set()
    for ex in examples:
        tid=str(ex['id'])
        if tid in ids: raise ValueError('Duplicate task ID: '+tid)
        ids.add(tid)
        ms=ex['messages']
        if [m['role'] for m in ms] != ['system','assistant','user','assistant','tool','assistant','user']:
            raise ValueError('Unexpected BOULDER structure: '+tid)
        if len(ms[3].get('tool_calls',[])) != 1:
            raise ValueError('Expected exactly one tool call: '+tid)
        if len(ex['trains']) != 1: raise ValueError('Expected one train: '+tid)
        train=ex['trains'][0]
        if json.loads(ms[4]['content']) != train or json.loads(ms[0]['content'].split('Trains:\n',1)[1]) != train:
            raise ValueError('Prices/context mismatch: '+tid)
        total=Decimal(0)
        for p in ex['people']:
            price=Decimal(train['price_first_class' if p['first_class'] else 'price_standard'].split()[0])
            total += price*(2 if p['ticket_type']=='return' else 1)*(1-Decimal(str(p['discount'])))
        if abs(total-Decimal(str(ex['total_price']))) > Decimal('0.000001'):
            raise ValueError('Ground truth mismatch: '+tid)

def export(folder,jobs,config,make_plots=False):
    rows=[]
    for job in jobs:
        path=folder/(job['run_id']+'.json')
        if path.exists(): rows.append(json.loads(path.read_text(encoding='utf-8')))
    if rows: csv_file(folder/'master_qwen.csv',rows,list(rows[0]))
    indexed={(r['task_id'],r['prompting_strategy'],r['setting']):r for r in rows}
    task_ids=list(dict.fromkeys(j['task_id'] for j in jobs))
    missing=len(jobs)-len(rows)
    truncated=sum(r['status']=='truncated' for r in rows)
    # Do not drop hard tasks with truncation; no final metrics until all planned generations finish.
    ready=missing==0 and all(r['status']=='ok' and not r['thinking_response'] for r in rows)
    status=dict(planned=len(jobs),saved=len(rows),missing=missing,truncated=truncated,
                generation_complete=ready,manual_review_required=True)
    save(folder/'status.json',status)
    print(f"Saved {len(rows)}/{len(jobs)}; truncated={truncated}; generation_complete={ready}",flush=True)
    review=[]
    for r in rows:
        other=indexed.get((r['task_id'],r['prompting_strategy'],'dialogue' if r['setting']=='isolated' else 'isolated'))
        changed=other is not None and r['correct'] != other['correct']
        if r['needs_review'] or r['correct'] is not True or changed:
            review.append(dict(r,paired_outcome_changed=changed,manual_category='',manual_notes=''))
    if rows:
        csv_file(folder/'review_candidates.csv',review,list(rows[0])+['paired_outcome_changed','manual_category','manual_notes'])
    if not ready:
        print('Metrics withheld: complete every planned condition; inspect truncations before continuing.')
        return status
    metrics=[]; pairs=[]; baseline=None
    for s in STRATEGIES:
        ic=sum(indexed[i,s,'isolated']['correct'] for i in task_ids)
        dc=sum(indexed[i,s,'dialogue']['correct'] for i in task_ids)
        ia=100*ic/len(task_ids); da=100*dc/len(task_ids); gap=ia-da
        if baseline is None: baseline=gap
        metrics.append(dict(prompting_strategy=s,n=len(task_ids),isolated_correct=ic,dialogue_correct=dc,
                            isolated_accuracy=ia,dialogue_accuracy=da,gap_pp=gap,delta_gap_pp=baseline-gap))
        counts=dict(both_correct=0,dialogue_introduced_error=0,dialogue_fixed_error=0,both_incorrect=0)
        for i in task_ids:
            a=indexed[i,s,'isolated']['correct']; b=indexed[i,s,'dialogue']['correct']
            k='both_correct' if a and b else 'dialogue_introduced_error' if a else 'dialogue_fixed_error' if b else 'both_incorrect'
            counts[k]+=1
        pairs.append(dict(prompting_strategy=s,**counts))
        print(f'{s}: isolated={ia:.1f}%, dialogue={da:.1f}%, gap={gap:+.1f} pp, delta={baseline-gap:+.1f} pp')
    csv_file(folder/'metrics.csv',metrics,list(metrics[0]))
    csv_file(folder/'paired_analysis.csv',pairs,list(pairs[0]))
    if make_plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        labels=['Zero-shot\nDirect','Zero-shot\nCoT','Few-shot\nDirect','Few-shot\nCoT']
        captions=[]
        for kind in ['accuracy','gap','delta_gap']:
            fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
            x=list(range(4))
            if kind=='accuracy':
                for offset,field,label in [(-.19,'isolated_accuracy','Isolated'),(.19,'dialogue_accuracy','Dialogue')]:
                    bars=ax.bar([a+offset for a in x],[r[field] for r in metrics],width=.38,label=label)
                    ax.bar_label(bars,fmt='%.1f',padding=3)
                ax.set_ylim(0,110); ax.legend(); ax.set_ylabel('Accuracy (%)')
                caption='Accuracy by prompting strategy and setting, scored after ROUND_HALF_UP to two decimal places.'
            else:
                field='gap_pp' if kind=='gap' else 'delta_gap_pp'
                bars=ax.bar(x,[r[field] for r in metrics],color='#377eb8')
                ax.bar_label(bars,fmt='%.1f',padding=3); ax.axhline(0,color='black',lw=.8)
                ax.margins(y=.25); ax.set_ylabel('Percentage points')
                caption=('Dialogue gap = isolated accuracy minus dialogue accuracy.' if kind=='gap' else
                         'Gap reduction relative to zero-shot direct: baseline gap minus strategy gap; baseline is zero by definition.')
            ax.set_xticks(x,labels); ax.set_title(f'Qwen3-4B: {kind.replace("_"," ")} (N={len(task_ids)})')
            fig.savefig(folder/(kind+'.png'),dpi=180); fig.savefig(folder/(kind+'.pdf')); plt.close(fig)
            captions.append(caption+f' N={len(task_ids)} paired tasks. Descriptive point estimates; no uncertainty intervals. Pilot if N<30.')
        (folder/'figure_captions.txt').write_text('\n\n'.join(captions),encoding='utf-8')
    return status


def server_version():
    import urllib.request
    with urllib.request.urlopen(
        "http://127.0.0.1:11434/api/version", timeout=10
    ) as response:
        return json.load(response)


def main():
    from ollama import Client
    ap=argparse.ArgumentParser()
    ap.add_argument('--dataset',required=True); ap.add_argument('--output',required=True)
    ap.add_argument('--n',type=int,default=3); ap.add_argument('--max-new',type=int,default=24)
    ap.add_argument('--max-tokens',type=int,default=1024)
    ap.add_argument('--phase',choices=['pilot','main'],default='pilot')
    args=ap.parse_args()
    if args.phase=='main' and args.n!=30: raise ValueError('Main experiment requires exactly 30 tasks')
    if args.max_new<1 or args.max_tokens<1: raise ValueError('Limits must be positive')
    data=json.loads(Path(args.dataset).read_text(encoding='utf-8-sig'))
    examples=data if isinstance(data,list) else data['examples']
    if not 0<args.n<=len(examples): raise ValueError('Invalid sample size')
    examples=examples[:args.n]; validate_data(examples)
    client=Client(host='http://127.0.0.1:11434',timeout=300)
    listed=client.list().model_dump()['models']
    model=next((m for m in listed if m.get('model')==MODEL),None)
    if not model: raise RuntimeError('First run: ollama pull '+MODEL)
    info=client.show(MODEL).model_dump()
    metadata=info.get('modelinfo',{})
    if 'thinking' in str(metadata.get('general.finetune','')).lower():
        raise RuntimeError('Thinking-only weights detected; do not run this protocol')
    options=dict(temperature=.7,top_p=.8,top_k=20,min_p=0.0,repeat_penalty=1.0,
                 seed=42,num_ctx=8192,num_predict=args.max_tokens)
    config=dict(protocol=PROTOCOL,phase=args.phase,model=MODEL,model_digest=model['digest'],think=False,
                options=options,dataset_hash=digest(data),task_ids=[str(e['id']) for e in examples],
                code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                evaluation='Decimal ROUND_HALF_UP to 0.01 for prediction and ground truth',
                demonstrations=FEW_SHOT_DEMOS,demonstration_set='synthetic_2shot_30_39',
                dialogue='BOULDER fixed history; tool call serialized as assistant text; tool result as labelled user text',
                ollama_version=server_version(),python_ollama_version=version('ollama'),
                model_template=info.get('template'),model_metadata=metadata)
    folder=Path(args.output)/args.phase/digest(config)[:16]; folder.mkdir(parents=True,exist_ok=True)
    save(folder/'manifest.json',config)
    jobs=[]
    for e in examples:
        for s in STRATEGIES:
            for t in SETTINGS:
                messages=build_messages(e,s,t)
                job=dict(task_id=str(e['id']),prompting_strategy=s,setting=t,ground_truth=str(e['total_price']),messages=messages)
                job['run_id']=digest(job); jobs.append(job)
    save(folder/'prompts.json',jobs)
    print('Persistent results:',folder,flush=True)
    done=0; exit_code=0
    try:
        for job in jobs:
            path=folder/(job['run_id']+'.json')
            if path.exists():
                row=json.loads(path.read_text(encoding='utf-8'))
                if row['status']=='truncated' or row['thinking_response']:
                    print('Saved truncation blocks this protocol. Inspect it; a changed limit creates a separate run.')
                    exit_code=2; break
                if row['status']=='ok': continue
            if done>=args.max_new: break
            started=time.monotonic()
            try:
                response=client.chat(model=MODEL,messages=job['messages'],think=False,options=options,keep_alive='30m').model_dump()
            except Exception as exc:
                with (folder/'errors.jsonl').open('a',encoding='utf-8') as f:
                    f.write(json.dumps(dict(run_id=job['run_id'],error=str(exc),timestamp=time.time()))+'\n')
                print('Request failed; rerun after resolving:',exc,flush=True); exit_code=1; break
            text=response['message'].get('content','')
            pred,method,reason=extract_number(text)
            truncated=response.get('done_reason')=='length'
            thinking=response['message'].get('thinking') or ''
            row=dict(run_id=job['run_id'],task_id=job['task_id'],model=MODEL,model_digest=model['digest'],
                     setting=job['setting'],prompting_strategy=job['prompting_strategy'],ground_truth=job['ground_truth'],
                     parsed_answer=pred,correct=None if truncated else is_correct(pred,job['ground_truth']),
                     parser_method=method,parser_note=reason,full_response=text,thinking_response=thinking,
                     status='truncated' if truncated else 'ok',needs_review=truncated or method!='boxed' or bool(reason) or bool(thinking),
                     temperature=.7,seed=42,prompt_version=PROTOCOL,demonstration_set='synthetic_2shot_30_39',
                     context_window=8192,max_output_tokens=args.max_tokens,think=False,
                     seconds=time.monotonic()-started,prompt_tokens=response.get('prompt_eval_count'),
                     output_tokens=response.get('eval_count'),done_reason=response.get('done_reason'))
            save(path,row); done+=1
            print(f"Saved {done}: {job['task_id']} {job['prompting_strategy']} {job['setting']} | {row['seconds']:.1f}s | {row['status']} | correct={row['correct']}",flush=True)
            export(folder,jobs,config)
            if truncated or thinking:
                print('Inspect truncation/unexpected thinking before continuing.'); exit_code=2; break
    finally:
        status=export(folder,jobs,config,make_plots=True)
    print('Session saved:',done,'; complete:',status['generation_complete'])
    return exit_code

if __name__=='__main__':
    sys.exit(main())
