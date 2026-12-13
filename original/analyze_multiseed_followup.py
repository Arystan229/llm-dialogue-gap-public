"""Exploratory paired task-block bootstrap; seeds fixed, no generation and no score replacement."""
from pathlib import Path
import json,csv,hashlib,sys,platform
from datetime import datetime,timezone
import numpy as np
sys.stdout.reconfigure(encoding='utf-8')
BASE=Path(__file__).resolve().parents[1];SOURCE=BASE/'outputs/multiseed_audit_20261025';OUT=BASE/'outputs/multiseed_followup_20261025'
OUT.mkdir(exist_ok=True)
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dump(name,x):(OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def writecsv(name,x):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
source=SOURCE/'combined_2160.csv'; annotations=OUT/'review_annotations_69.json'
plan=dict(analysis='exploratory_task_block_percentile_bootstrap',data_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    review_sha256=hashlib.sha256(annotations.read_bytes()).hexdigest(),
    sampling_unit='task_id: all models, settings, strategies and seeds travel together',
    n_distinct_tasks=30,observed_seeds=[42,43,44],seeds_treated_as_fixed=True,n_bootstrap=100000,analysis_rng_seed=20261025,
    interval='pointwise central 95% percentile, numpy linear quantile',
    estimand='mean accuracy/gap/delta over the three observed seeds and empirical tasks',
    warning='First 30 tasks nonrandom. Conditional exploratory intervals, not population guarantees or joint task-and-seed uncertainty. No multiplicity adjustment or hypothesis tests.',
    sensitivity='Separate manual-format recovery only for explicitly correct completed finals in reviewed flagged cases. Primary unchanged.',
    timing='Analysis method chosen after viewing initial results; saved before this bootstrap calculation.',
    numpy_version=np.__version__,python_version=platform.python_version())
path=OUT/'STATISTICAL_PLAN.json'
if path.exists():
    prior=json.loads(path.read_text(encoding='utf-8'));assert {k:v for k,v in prior.items() if k!='recorded_utc'}==plan
else:dump('STATISTICAL_PLAN.json',{**plan,'recorded_utc':datetime.now(timezone.utc).isoformat()})
rr=rows(source); models=['qwen3:4b-q4_K_M','llama3.1:8b-instruct-q4_K_M','gemma3:4b-it-q4_K_M'];seeds=[42,43,44]
strategies=['zero_shot_direct','zero_shot_cot','few_shot_direct','few_shot_cot'];settings=['isolated','dialogue']
index={(r['model'],int(r['seed']),r['prompting_strategy'],r['setting'],int(r['task_id'])):r for r in rr}
assert len(index)==len(rr)==2160
# shape model, seed, strategy, setting, task
a=np.empty((3,3,4,2,30),dtype=np.int8)
for mi,m in enumerate(models):
    for si,s in enumerate(seeds):
        for ti,t in enumerate(strategies):
            for ci,c in enumerate(settings):
                for task in range(30):a[mi,si,ti,ci,task]=index[(m,s,t,c,task)]['correct'].lower()=='true'
review=json.loads(annotations.read_text(encoding='utf-8'));b=a.copy();changes=[]
for r in review:
    if r['review_outcome']!='correct_number_format_rejection':continue
    pos=(models.index(r['model']),seeds.index(r['seed']),strategies.index(r['prompting_strategy']),settings.index(r['setting']),r['task_id'])
    assert a[pos]==0 and r['status']=='ok';b[pos]=1;changes.append(r)
assert int(b.sum()-a.sum())==10
paired=[];byseed=[]
for mi,m in enumerate(models):
    for si,s in enumerate(seeds):
        for ti,t in enumerate(strategies):
            I,D=a[mi,si,ti]
            cats=np.where(I==1,np.where(D==1,'both_correct','isolated_only_correct'),np.where(D==1,'dialogue_only_correct','both_incorrect'))
            record=dict(model=m,seed=s,prompting_strategy=t,n_distinct_tasks=30,n_pairs=30)
            for c in ['both_correct','isolated_only_correct','dialogue_only_correct','both_incorrect']:record[c]=int(np.sum(cats==c))
            assert sum(record[c] for c in ['both_correct','isolated_only_correct','dialogue_only_correct','both_incorrect'])==30
            record['gap_pp']=100*(record['isolated_only_correct']-record['dialogue_only_correct'])/30
            assert np.isclose(record['gap_pp'],100*np.mean(I-D));byseed.append(record)
            for task in range(30):paired.append(dict(model=m,seed=s,prompting_strategy=t,task_id=task,isolated_correct=bool(I[task]),dialogue_correct=bool(D[task]),paired_outcome=str(cats[task])))
writecsv('paired_outcomes_1080.csv',paired);writecsv('paired_counts_by_seed.csv',byseed)
pooled=[]
for m in models:
    for t in strategies:
        group=[r for r in byseed if r['model']==m and r['prompting_strategy']==t]
        row=dict(model=m,prompting_strategy=t,n_distinct_tasks=30,n_seeds=3,n_task_seed_pairs=90)
        for c in ['both_correct','isolated_only_correct','dialogue_only_correct','both_incorrect']:row[c]=sum(r[c] for r in group)
        row['gap_pp']=100*(row['isolated_only_correct']-row['dialogue_only_correct'])/90;pooled.append(row)
writecsv('paired_counts_three_seeds.csv',pooled)
# Average within each task first; preserve paired covariance in all contrasts.
taskmeans=a.mean(axis=1)*100
descriptors=[];vectors=[]
for mi,m in enumerate(models):
    basegap=taskmeans[mi,0,0]-taskmeans[mi,0,1]
    for ti,t in enumerate(strategies):
        I,D=taskmeans[mi,ti];gap=I-D
        for metric,v in [('isolated_accuracy',I),('dialogue_accuracy',D),('gap_pp',gap),('delta_gap_pp',basegap-gap)]:
            descriptors.append((m,t,metric));vectors.append(v)
    descriptors.append((m,'all_conditions','overall_accuracy'));vectors.append(taskmeans[mi].mean(axis=(0,1)))
v=np.array(vectors).T;assert v.shape==(30,51)
rng=np.random.default_rng(plan['analysis_rng_seed']);indices=rng.integers(0,30,size=(plan['n_bootstrap'],30))
weights=np.zeros((len(indices),30),dtype=np.int16)
np.add.at(weights,(np.arange(len(indices))[:,None],indices),1)
assert np.all(weights.sum(axis=1)==30)
boot=(weights@v)/30
# Independent direct-index check on first 20 resamples validates block mapping and means.
assert np.allclose(boot[:20],v[indices[:20]].mean(axis=1))
lo,hi=np.quantile(boot,[.025,.975],axis=0,method='linear')
cis=[]
for j,(m,t,metric) in enumerate(descriptors):
    if t=='zero_shot_direct' and metric=='delta_gap_pp':assert lo[j]==hi[j]==0
    cis.append(dict(model=m,prompting_strategy=t,metric=metric,estimate=float(v[:,j].mean()),ci_low=float(lo[j]),ci_high=float(hi[j]),
        n_task_blocks=30,n_seeds_fixed=3,bootstrap_replicates=plan['n_bootstrap'],interval_scope='conditional_on_observed_seeds_nonrandom_tasks_exploratory'))
writecsv('conditional_task_bootstrap_ci.csv',cis)
summary=rows(SOURCE/'seed_summary.csv')
for x in summary:
    for metric in ('isolated_accuracy','dialogue_accuracy','gap_pp','delta_gap_pp'):
        z=next(y for y in cis if y['model']==x['model'] and y['prompting_strategy']==x['prompting_strategy'] and y['metric']==metric)
        assert np.isclose(z['estimate'],float(x[metric+'_mean']))
sensitivity=[]
for mi,m in enumerate(models):
    for ti,t in enumerate(strategies):
        row=dict(model=m,prompting_strategy=t,n_distinct_tasks=30,n_seeds=3)
        for label,arr in [('primary',a),('format_review_diagnostic',b)]:
            I=float(arr[mi,:,ti,0].mean()*100);D=float(arr[mi,:,ti,1].mean()*100)
            bg=float((arr[mi,:,0,0]-arr[mi,:,0,1]).mean()*100)
            row[label+'_isolated_accuracy']=I;row[label+'_dialogue_accuracy']=D;row[label+'_gap_pp']=I-D;row[label+'_delta_gap_pp']=bg-(I-D)
        row['additional_correct']=int(b[mi,:,ti].sum()-a[mi,:,ti].sum());sensitivity.append(row)
writecsv('format_sensitivity.csv',sensitivity)
interface=[]
for mi,m in enumerate(models):
    for ti,t in enumerate(strategies):
        I=float(a[mi,1:,ti,0].mean()*100);D=float(a[mi,1:,ti,1].mean()*100)
        interface.append(dict(model=m,prompting_strategy=t,seeds='43,44',n_tasks=30,isolated_accuracy=I,dialogue_accuracy=D,gap_pp=I-D))
writecsv('seeds_43_44_only.csv',interface)
dump('analysis_validation.json',dict(passed=True,primary_rows=2160,paired_records=len(paired),paired_count_rows=len(byseed),pooled_count_rows=len(pooled),ci_rows=len(cis),
    checked_bootstrap_direct_index=20,primary_estimates_match=True,primary_data_unchanged=hashlib.sha256(source.read_bytes()).hexdigest()==plan['data_sha256'],
    manual_diagnostic_additional_correct=10,task_blocks=30,seed_uncertainty_in_ci=False,source_plan='STATISTICAL_PLAN.json'))
for mi,m in enumerate(models):print(m,'primary',int(a[mi].sum()),'diagnostic',int(b[mi].sum()))
for x in cis:
    if x['metric'] in ('gap_pp','delta_gap_pp'):print(x['model'],x['prompting_strategy'],x['metric'],round(x['estimate'],2),round(x['ci_low'],2),round(x['ci_high'],2))
