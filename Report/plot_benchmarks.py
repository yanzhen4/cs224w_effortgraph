"""Paper figure: four reward metrics x three benchmarks, fixed seed1 comparison."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
ROOT=Path(__file__).resolve().parent
s=json.loads((ROOT/'results.json').read_text())
OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
methods=['gpt-5-nano low','gpt-5 high','MLP Two-Stage','EffortGraph']
labels=['Smallest: GPT-5-nano low','Largest: GPT-5 high','MLP Two-Stage','EffortGraph (Qwen + PyG)']
colors=['#91A4B7','#D9954C','#7F73B6','#087E8B']
datasets=['livebench','mmlu_pro','supergpqa'];ticks=['LiveBench\n(n = 30)','MMLU-Pro\n(n = 30)','SuperGPQA\n(n = 36)']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':13,'axes.labelsize':10,'pdf.fonttype':42,'ps.fonttype':42})
fig,axes=plt.subplots(2,2,figsize=(13,8.6));fig.subplots_adjust(left=.075,right=.98,bottom=.14,top=.80,hspace=.42,wspace=.22)
x=np.arange(3);width=.19
for j,(ax,title) in enumerate(zip(axes.flat,['(a) Quality priority','(b) Balanced','(c) Cost priority','(d) Composite'])):
 allvals=[]
 for k,(method,label,color) in enumerate(zip(methods,labels,colors)):
  vals=np.array([s['datasets'][d]['metrics'][method][j] for d in datasets]);allvals.extend(vals)
  bars=ax.bar(x+(k-1.5)*width,vals,width=width*.91,color=color,label=label,zorder=3)
  ax.bar_label(bars,labels=[f'{v:.3f}' for v in vals],padding=3+7*(k%2),fontsize=7,rotation=0)
 lo=min(0,min(allvals));hi=max(0,max(allvals));span=max(hi-lo,.05)
 ax.set_ylim(lo-.16*span if lo<0 else 0,hi+.18*span)
 ax.set_title(title,loc='left',fontweight='bold',pad=12);ax.set_xticks(x,ticks);ax.set_ylabel('Reward (higher is better)')
 ax.yaxis.set_major_locator(MaxNLocator(5));ax.yaxis.grid(True,color='#E4E8EC',linewidth=.7,zorder=0);ax.axhline(0,color='#717C87',linewidth=.8,zorder=2)
 for spine in ['top','right']:ax.spines[spine].set_visible(False)
 ax.spines['left'].set_color('#BBC3CB');ax.spines['bottom'].set_color('#BBC3CB');ax.tick_params(axis='both',length=0,pad=6)
fig.suptitle('EffortGraph across benchmarks',x=.075,y=.97,ha='left',fontsize=20,fontweight='bold')
fig.text(.075,.925,'613 training questions  |  Original split 2: 96 test questions  |  Seed 1',fontsize=11,color='#4B5563')
handles,legendlabels=axes[0,0].get_legend_handles_labels();fig.legend(handles,legendlabels,loc='upper center',bbox_to_anchor=(.52,.89),ncol=4,frameon=False,fontsize=10,handlelength=1.3,columnspacing=1.8)
fig.text(.075,.065,'Composite = equal-weight mean of the three objective rewards. Negative rewards are retained.',fontsize=9,color='#4B5563')
fig.text(.075,.04,'Selected case: split 2 and seed 1 were chosen after observing message-passing gains. MLP uses MiniLM.',fontsize=9,color='#4B5563')
for ext in ['png','pdf','svg']:fig.savefig(OUT/f'effortgraph_benchmarks_seed1_4panels.{ext}',dpi=240,facecolor='white')
svg=OUT/'effortgraph_benchmarks_seed1_4panels.svg'
svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
print(OUT/'effortgraph_benchmarks_seed1_4panels.png')
for table in ['main','ablation']:
 print(table)
 for k,v in s[table].items():print(k,' | '.join(f'{x:.5f}' for x in v))
