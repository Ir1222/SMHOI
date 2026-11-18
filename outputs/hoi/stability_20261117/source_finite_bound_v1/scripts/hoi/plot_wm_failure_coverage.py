"""Plot measured saved-Replay coverage and frozen WM fitting diagnostics."""
import json
from pathlib import Path
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parents[2]/'outputs/hoi/stability_20261116'
coverage=[json.loads((root/f'wm_failure_coverage_{n}.json').read_text()) for n in ['original5000','no_time_mc','target_td']]
fit=[json.loads((root/(n+'_replay_failure_fit')/'replay_failure_fit.json').read_text()) for n in ['no_time_mc','target_td']]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,3,figsize=(13.4,4.3),layout='constrained')
no_positive=[100*d['windows']['8']['probability_minibatch_has_no_failure_label'] for d in coverage]
axes[0].bar(range(3),no_positive,color=['#8a9ba8','#286f9a','#ba6846'],width=.62)
axes[0].set(xticks=range(3),xticklabels=['Original 5000','MC','MC + TD target'],ylim=(0,110),ylabel='Probability (%)',title='A  Minibatch contains no failure label')
for i,x in enumerate(no_positive):axes[0].text(i,x+2,f'{x:.1f}%',ha='center')
x=np.arange(2)
for offset,group,label,color in [(-.18,'uniform8192','Uniform windows','#286f9a'),(.18,'all_failure_ending','Failure-ending windows','#ba6846')]:
 values=[d['groups'][group]['endpoint']['root_orientation_error_rad']['mean']*180/math.pi for d in fit]
 axes[1].bar(x+offset,values,width=.34,color=color,label=label)
 for i,v in enumerate(values):axes[1].text(i+offset,v+.15,f'{v:.2f}',ha='center',fontsize=9)
axes[1].set(xticks=x,xticklabels=['MC','MC + TD target'],ylim=(0,12),ylabel='Mean angle error (degrees)',title='B  Eight-step root orientation error');axes[1].legend(frameon=False,fontsize=8,loc='upper right')
recalls=[100*d['groups']['all_failure_ending']['term_recall'] for d in fit]
axes[2].bar(x,recalls,width=.6,color=['#286f9a','#ba6846'])
for i,(d,v) in enumerate(zip(fit,recalls)):
 n=d['groups']['all_failure_ending']['positive_targets'];axes[2].text(i,v+1,f'{v:.2f}%\n({round(n*v/100)}/{n})',ha='center')
axes[2].set(xticks=x,xticklabels=['MC','MC + TD target'],ylim=(0,24),ylabel='Failure recall at p > 0.5 (%)',title='C  Failure recognition on predicted poses')
fig.suptitle('Low average WM error does not establish failure reliability',fontsize=14,fontweight='bold')
fig.supxlabel('Saved training Replay; frozen models. A: sampling expectations. B/C: in-sample diagnostics, not independent trials.',fontsize=9)
out=root/'figures/wm_failure_coverage';fig.savefig(out.with_suffix('.png'),dpi=180);fig.savefig(out.with_suffix('.svg'))
out.with_suffix('.json').write_text(json.dumps({'inputs':[d['checkpoint_sha256'] for d in coverage],
 'zero_positive_batch_percent':no_positive,'failure_recall_percent':recalls,
 'physical_steps':0,'optimizer_updates':0,'scope':'Saved Replay population and frozen in-sample model fitting; not heldout generalization.'},indent=2)+'\n')
