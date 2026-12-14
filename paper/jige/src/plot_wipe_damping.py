"""Fig. 13 in the paper palette: same data and computations as analysis/plot_wipe_time_domain.py."""
import json, sys
from pathlib import Path
from statistics import mean
import numpy as np, matplotlib as mpl
mpl.use('Agg'); import matplotlib.pyplot as plt
root=Path(sys.argv[1]); out=Path(sys.argv[2])
K,G,B='#222831','#A18A57','#35465B'
def ink(c,t): return mpl.colors.to_hex(1-t+t*np.array(mpl.colors.to_rgb(c)))
mpl.rcParams.update({'font.size':7.6,'axes.labelsize':7.6,'xtick.labelsize':7.0,'ytick.labelsize':7.0,
  'font.family':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','axes.unicode_minus':True,
  'axes.edgecolor':ink(K,.7),'xtick.color':ink(K,.7),'ytick.color':ink(K,.7),'axes.labelcolor':K})
s=json.loads((root/'processed_data/wipe_time_domain/holdout/score.json').read_bytes())
stock,damper,soft=ink(K,.4),B,G
fig,axes=plt.subplots(1,3,figsize=(7.0,2.15),layout='constrained')
for j,(m,hue,lab) in enumerate([('damper',damper,'Damper'),('soft',soft,'Soft pad')]):
    v=s['by_mechanism'][f'{m}_0']
    axes[0].bar([i+(j-.5)*.3 for i in range(2)],[v['mean_abs_early_N'],v['mean_abs_late_N']],width=.28,color=hue,label=lab)
axes[0].set(xticks=(0,1),xticklabels=('Early peak','Late median'),ylabel='Mean absolute change (N)')
axes[0].legend(loc='upper right',frameon=False,fontsize=6.8,handlelength=1.0)
for ax,rule in [(axes[1],'geometry'),(axes[2],'estimated_force')]:
    for j,(m,hue,lab) in enumerate([('stock',stock,'Stock'),('damper',damper,'Damper'),('soft',soft,'Soft pad')]):
        est=[mean([u['revealed'] for u in s['budget_effects'] if (u['rule'],u['endpoint'],u['metric'],u['target'])==(rule,ph,'area',f'0_{m}')])
             for ph in ('early_force_N','late_force_N')]
        ax.bar([i+(j-1)*.25 for i in range(2)],est,width=.22,color=hue,label=lab)
    ax.axhline(0,color=ink(K,.6),lw=.6)
    ax.set(xticks=(0,1),xticklabels=('Early peak','Late median'),ylabel='Four minus one, risk area',ylim=(-.36,.22))
    ax.legend(loc='lower right' if rule=='geometry' else 'upper right',frameon=False,fontsize=6.8,handlelength=1.0)
for ax,(L,t,sub) in zip(axes,[('A','Mechanical effect','Damper and soft pad vs. stock'),('B','Geometry selection','Search harm by plant'),('C','Early-force selection','Search harm by plant')]):
    ax.spines[['top','right']].set_visible(False)
    ax.set_title(f'{L}  {t}\n',loc='left',fontsize=7.8,color=K)
    ax.text(0,1.035,sub,transform=ax.transAxes,fontsize=6.8,color=ink(K,.6),va='bottom')
fig.savefig(out,metadata={'CreationDate':None,'ModDate':None})
