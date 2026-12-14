"""Drawing conventions shared by the paper and the evidence atlas."""
from pathlib import Path
from collections import defaultdict, Counter
import gzip,json,math,hashlib
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Circle, Polygon, FancyArrowPatch, Arc, PathPatch, Ellipse
from matplotlib.path import Path as Curve
from matplotlib.ticker import MaxNLocator, PercentFormatter, FuncFormatter
from matplotlib import colors
R=Path(__file__).resolve().parents[2]
D=R/'processed_data';F=R/'figures/atlas';OUT=D/'visual_atlas';TMP=R/'tmp/pdfs/atlas'
for p in (OUT,F,TMP):p.mkdir(parents=True,exist_ok=True)
K='#222831';G='#A18A57';B='#35465B';V='#625D78';S='#DADDE2';W='#ffffff'
def tint(c,p):return colors.to_hex(np.array(colors.to_rgb(c))*p+1-p)
M=tint(K,.76);T=tint(S,.48)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
 'axes.linewidth':.6,'axes.edgecolor':tint(K,.48),'xtick.color':M,'ytick.color':M,'text.color':K,'axes.labelcolor':K,
 'xtick.major.size':2.6,'ytick.major.size':2.6,'xtick.major.width':.55,'ytick.major.width':.55,
 'xtick.labelsize':8.1,'ytick.labelsize':8.1,'axes.labelsize':8.9,'axes.labelpad':3,'xtick.major.pad':3,'ytick.major.pad':3,
 'legend.frameon':False,'legend.fontsize':8.1,'legend.handlelength':1.7,'legend.borderaxespad':.24,
 'legend.handletextpad':.45,'legend.columnspacing':1.15,'legend.labelspacing':.32,'lines.linewidth':1.12,
 'mathtext.fontset':'stix','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'peak-dusk-atlas',
 'axes.unicode_minus':True,'figure.facecolor':W,'axes.facecolor':W,'savefig.facecolor':W,'path.simplify':False})
def get(s):
 p=D/s
 with (gzip.open(p,'rt',encoding='utf8') if p.suffix=='.gz' else p.open(encoding='utf8')) as f:return json.load(f)
def lines(s):
 with gzip.open(D/s,'rt',encoding='utf8') as f:return [json.loads(t) for t in f]
def put(s,d):
 (OUT/(s+'.json')).write_text(json.dumps(d,indent=1,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))+'\n',encoding='utf8')
def boot(x,seed=1221):
 x=np.array(x,dtype=float);idx=np.random.default_rng(seed).integers(len(x),size=(10000,len(x)))
 return np.percentile(x[idx].mean(axis=1),[2.5,97.5],axis=0)
def page(title,right,h=6.25):
 f=plt.figure(figsize=(8.7,h));f.text(.015,1-.27/h,title,fontsize=14.4,family='DejaVu Serif',color=K)
 f.text(.986,1-.259/h,right,ha='right',fontsize=8.1,color=M,weight='bold')
 f.add_artist(Line2D([.015,.985],[1-.38/h]*2,transform=f.transFigure,lw=.8,c=K))
 return f
def ax(f,box,title='',grid='y'):
 a=f.add_axes(box);a.set_axisbelow(True)
 if grid:a.grid(axis=grid,color=S,linewidth=.54,alpha=.82)
 if title:
  a.text(0,1+0.123/(box[3]*f.get_figheight()),title,ha='left',va='bottom',fontsize=9.55,weight='bold',transform=a.transAxes)
 return a
def two(f,labels,widths=(.37,.385),starts=(.084,.595),grid=('y','y','y','y')):
 return [ax(f,[starts[i%2],.584 if i<2 else .09,widths[i%2],.282 if i<2 else .303],title,grid[i]) for i,title in enumerate(labels)]
def note(a,x,y,t,c=K,size=8.1,ha='left',va='top',**kw):
 return a.text(x,y,t,color=c,fontsize=size,ha=ha,va=va,transform=a.transAxes,**kw)
def key(a,labels,loc='best',**kw):
 handles=[Line2D([],[],c=c,marker=mk,lw=1.55,ls=ls,ms=4,mfc=W if op else c,mew=.95,label=t) for t,c,mk,ls,op in labels]
 return a.legend(handles=handles,loc=loc,**kw)
def pretty(a):a.yaxis.set_major_formatter(PercentFormatter(1,0))
def hzero(a):a.axhline(0,lw=.95,c=K,zorder=1)
def save(f,name):
 f.canvas.draw()
 rr=f.canvas.get_renderer();bb=f.bbox
 for txt in f.findobj(mpl.text.Text):
  if not txt.get_visible() or not txt.get_text() or txt.get_clip_on():continue
  q=txt.get_window_extent(rr)
  if q.x0< -1 or q.x1>bb.x1+1 or q.y0< -1 or q.y1>bb.y1+1: print('Inspect edge',name,txt.get_text()[:40],q.bounds)
 f.savefig(F/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None,'Creator':'Physical response study'},dpi=380)
 f.savefig(F/(name+'.svg'),metadata={'Date':None},dpi=380)
 f.savefig(TMP/(name+'.png'),dpi=128)
 plt.close(f)
 print('Rendered',name,flush=True)
def marks(a,x,y,**kw):a.scatter(x,y,**kw)
def tickids(xs,step=1):return [str(x) if i%step==0 else '' for i,x in enumerate(xs)]
def weights(n):
 return np.array([[math.comb(n-1-i,m-1)/math.comb(n,m) for i in range(n)] for m in range(1,n+1)])
def stack(a,seq,ys,ls="solid",color=B):
 for x,y in zip(seq,ys):a.plot(x,y,color=color,alpha=.18,lw=.55,ls=ls)
