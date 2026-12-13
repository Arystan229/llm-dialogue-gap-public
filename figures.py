"""Regenerate Figures 1–3 with the original plotting logic."""
from pathlib import Path
import csv
import os

import sys
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'results'
os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".matplotlib"))

def read_rows(name):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

metrics = read_rows('metrics_by_seed.csv')
summary = read_rows('seed_summary.csv')
names={'qwen3:4b-q4_K_M':'Qwen3-4B','llama3.1:8b-instruct-q4_K_M':'Llama 3.1 8B','gemma3:4b-it-q4_K_M':'Gemma 3 4B'}
strategies=['zero_shot_direct','zero_shot_cot','few_shot_direct','few_shot_cot']
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
figdir=OUT/'figures';figdir.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
def finish(fig,name,title,caption):
    fig.suptitle(title,fontsize=15,y=.99)
    fig.text(.5,.01,caption,ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.95))
    fig.savefig(figdir/(name+'.png'));fig.savefig(figdir/(name+'.pdf'));plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(14,4.6),sharey=True)
for ax,(model,label) in zip(axs,names.items()):
    for offset,setting,color in [(-.18,'isolated','#2864a8'),(.18,'dialogue','#d0742b')]:
        means=[float(next(x for x in summary if x['model']==model and x['prompting_strategy']==s)[setting+'_accuracy_mean']) for s in strategies]
        pos=[i+offset for i in range(4)]
        ax.bar(pos,means,width=.34,color=color,alpha=.7,label=setting.title())
        for seed,jitter in [(42,-.06),(43,0),(44,.06)]:
            vals=[float(next(x for x in metrics if x['model']==model and int(x['seed'])==seed and x['prompting_strategy']==s)[setting+'_accuracy']) for s in strategies]
            ax.scatter([p+jitter for p in pos],vals,s=20,color=color,edgecolor='white',linewidth=.5,zorder=3)
    ax.set_title(label);ax.set_xticks(range(4),['ZS Direct','ZS CoT','FS Direct','FS CoT'],rotation=20);ax.set_ylim(0,100);ax.grid(axis='y',alpha=.18)
axs[0].set_ylabel('Correct responses (%)');axs[-1].legend(loc='upper right')
finish(fig,'figure1_accuracy','Accuracy across models and prompting strategies','Bars: mean across seeds 42/43/44. Dots: individual seeds. Same 30 tasks; truncations count as failures. No confidence intervals.')
for field,name,title,ylabel in [('gap_pp','figure2_gap','Dialogue Gap across seeds','Isolated − Dialogue (percentage points)'),('delta_gap_pp','figure3_delta_gap','Change in signed Dialogue Gap relative to Zero-shot Direct','Baseline Gap − strategy Gap\n(percentage points)')]:
    fig,axs=plt.subplots(1,3,figsize=(14,4.6),sharey=True)
    observed = [float(r[field]) for r in metrics]
    limits = min(-30, min(observed)-3), max(55, max(observed)+3)
    for ax,(model,label) in zip(axs,names.items()):
        means=[float(next(x for x in summary if x['model']==model and x['prompting_strategy']==s)[field+'_mean']) for s in strategies]
        ax.bar(range(4),means,color='#8c9dac',alpha=.6,width=.6)
        for seed,offset,color in [(42,-.13,'#2864a8'),(43,0,'#d0742b'),(44,.13,'#4b8a61')]:
            vals=[float(next(x for x in metrics if x['model']==model and int(x['seed'])==seed and x['prompting_strategy']==s)[field]) for s in strategies]
            ax.scatter([i+offset for i in range(4)],vals,label=f'Seed {seed}',color=color,zorder=3)
        ax.axhline(0,color='black',linewidth=.7);ax.set_title(label);ax.set_xticks(range(4),['ZS Direct','ZS CoT','FS Direct','FS CoT'],rotation=20);ax.grid(axis='y',alpha=.18);ax.set_ylim(*limits)
    axs[0].set_ylabel(ylabel);axs[-1].legend(loc='upper right')
    finish(fig,name,title,'Bars: mean across three seeds. Points: individual seeds. Same 30 tasks; no confidence intervals. Interpret together with accuracy.')
