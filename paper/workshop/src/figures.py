"""Render at final print size. No random scatter or synthetic trajectories."""
import json, math
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
R=Path(__file__).resolve().parent.parent
F=R/'art'; D=R/'data'; TEMP=R/'build'/'previews'
F.mkdir(exist_ok=True);TEMP.mkdir(parents=True,exist_ok=True)
def data(n):return json.loads((D/(n+'.json')).read_text(encoding='utf8'))
K,G,B,V,S,W='#222831','#A18A57','#35465B','#625D78','#DADDE2','#FFFFFF'
def ink(c,t):return mpl.colors.to_hex(1-t+t*np.array(mpl.colors.to_rgb(c)))
M=ink(K,.83);faint=ink(S,.48)
mpl.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'stix','font.size':8.1,'axes.labelsize':8.04,
 'xtick.labelsize':7.78,'ytick.labelsize':7.78,'xtick.color':M,'ytick.color':M,'axes.labelcolor':K,'text.color':K,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.51,'axes.edgecolor':ink(K,.58),
 'xtick.major.size':2.3,'ytick.major.size':2.3,'xtick.major.width':.5,'ytick.major.width':.5,
 'xtick.major.pad':2,'ytick.major.pad':2,'axes.labelpad':2.3,'pdf.fonttype':42,'svg.fonttype':'none',
 'svg.hashsalt':'workshop-peak-dusk','figure.facecolor':W,'savefig.facecolor':W,'path.simplify':False})
def note(a,x,y,t,c=K,sz=7.75,ha='left',va='top',**kw):
 return a.text(x,y,t,transform=a.transAxes,color=c,fontsize=sz,ha=ha,va=va,**kw)
def strip(items,height=2.04):
 # left, right in inches. Panel headings state the ordinate and its units.
 height+=.16
 f=plt.figure(figsize=(7,height));out=[]
 for i,(left,right,title,unit) in enumerate(items):
  a=f.add_axes([left/7, .376/height,(right-left)/7,(height-.838)/height]);out.append(a)
  a.set_axisbelow(True);a.grid(axis='y',lw=.46,c=S)
  f.text(left/7,1-.098/height,chr(65+i),color=V,weight='normal',fontsize=8.55,va='center')
  f.text((left+.147)/7,1-.098/height,title,color=K,weight='normal',fontsize=8.65,va='center')
  f.text(left/7,1-.281/height,unit,color=M,fontsize=7.86,va='center')
 return (f,*out)
def four(title,h=2.04):
 return strip([(x,y,*label) for (x,y),label in zip([(.305,1.653),(2.052,3.398),(3.806,5.153),(5.574,6.91)],title)],h)
def zero(a):a.axhline(0,c=K,lw=.8)
def vzero(a):a.axvline(0,c=K,lw=.8)
def percent(a):a.yaxis.set_major_formatter(FuncFormatter(lambda x,t:str(round(100*x))+'%'))
def fmt(a,axis='y'):
 getattr(a,axis+'axis').set_major_formatter(FuncFormatter(lambda x,t: ('%g'%x).replace('-','−').replace('0.','.').replace('−.','−.')))
def save(f,name):
 f.canvas.draw();ren=f.canvas.get_renderer()
 for tx in f.findobj(mpl.text.Text):
  if not tx.get_visible() or not tx.get_text() or tx.get_clip_on():continue
  r=tx.get_window_extent(ren)
  if r.x0<-.5 or r.x1>f.bbox.width+.5 or r.y0<-.5 or r.y1>f.bbox.height+.5:print('edge',name,tx.get_text()[:40],r.bounds)
 f.savefig(F/(name+'.pdf'),dpi=450,metadata={'CreationDate':None,'ModDate':None,'Creator':'Workshop figures'})
 f.savefig(F/(name+'.svg'),dpi=450,metadata={'Date':None})
 f.savefig(TEMP/(name+'.png'),dpi=160);plt.close(f);print('rendered',name,flush=True)
def peak():
 p=data('peak');r=p['rows'];mix=[q for q in r if 0<sum(q['risk'])<16]
 f,a,b,c,d=four([('The menu','24 scenes × 16 slots'),('Missed peaks','True peak / limit'),('Selection','Violation rate'),('Restored pass','Risk change (pp)')],2.22)
 for i,q in enumerate(r):
  if q in mix:a.axhspan(i-.48,i+.48,fc=ink(G,.15),lw=0)
  for k,v in enumerate(q['risk']):a.plot(k,i,marker='s' if v else 'o',ms=2.68 if v else 2.38,mfc=B if v else W,mec=B if v else ink(B,.64),mew=.43)
  if q in mix:a.plot(q['new'],i,'D',mfc=W,mec=V,ms=3.79,mew=.96)
  b.scatter(q['sparse'],q['dense'],s=7,fc='none',ec=B,lw=.46,alpha=.43)
  j=q['winner'];b.plot(q['sparse'][j],q['dense'][j],marker='D',ms=3.32,mfc=G,mec=K,mew=.53)
 a.grid(False);a.spines[['left','bottom']].set_visible(False)
 a.add_patch(Rectangle((-.52,-.52),1.04,24.04,fill=False,ec=G,lw=.96))
 a.set(xticks=[0,3,7,11,15],xticklabels=[1,4,8,12,16],yticks=[0,5,11,17,23],yticklabels=[1,6,12,18,24],ylim=(23.66,-.7),xlim=(-.72,15.59),xlabel='Sparse rank')
 b.axhline(1,c=K,lw=.86);b.set(xlabel='Sampled / limit',xticks=[0,.05,.10],xlim=(-.005,.109),ylim=(0,2.12),yticks=[0,1,2]);fmt(b,'x')
 note(b,.98,.94,'13 of 24\nwinners\nover limit',ha='right',sz=7)
 for k,col,m,ls in [(0,G,'s','-'),(1,V,'D','--')]:
  for q in mix:c.plot(range(1,17),q['curves'][k],c=col,lw=.62,alpha=.48,ls=ls)
  c.plot(range(1,17),p['mean'][k],c=col,lw=1.6,ls=ls,marker=m,markevery=[0,15],ms=3.1)
  lo,hi=np.array(p['ci'])[:,k]*100
  d.hlines(6.83,lo,hi,color=col,lw=1.3);d.plot(100*(p['mean'][k][-1]-p['mean'][k][0]),6.83,m,ms=4,c=col)
 for i,q in enumerate(mix):
  y=np.array(q['curves']);z=(y[:2,-1]-y[:2,0])*100
  d.plot(z,[i,i],c=ink(B,.36),lw=1.07);d.plot(z[0],i,'s',c=G,ms=3.88);d.plot(z[1],i,'D',c=V,ms=3.5)
 c.set(xlabel='Candidates',xlim=(.36,16.63),ylim=(-.033,1.035),xticks=[1,4,8,12,16],yticks=[0,.5,1]);percent(c)
 d.grid(False);vzero(d);d.axhline(5.86,c=S,lw=.67)
 d.set(xlabel='One to sixteen',xlim=(-104,104),xticks=[-80,0,80],ylim=(7.5,-.72),yticks=[0,1,2,3,4,5,6.83],yticklabels=[f"{q['id']:02d}" for q in mix]+['All'])
 save(f,'02_peak')
def dusk():
 q=data('dusk');arr=np.array(q['outcomes']);y=np.array(q['curves'])
 f,a,b,c,d=strip([(.247,1.942,'Four executions','16 resets × 16 slots'),(2.13,3.24,'Patterns','Success by arm'),(3.746,5.14,'Joint success','Success probability'),(5.525,6.91,'Stopping','Corridor units')],2.12)
 for i,z in enumerate(arr):
  for rank,j in enumerate(q['ranks'][i][0]):
   for l,o in enumerate(z[j]):
    a.add_patch(Rectangle((rank-.332+.38*(l%2),i-.348+.395*(l//2)),.288,.30,lw=.31,fc=B if o else W,ec=B if o else ink(B,.37)))
   if j==q['ranks'][i][1][0]:a.add_patch(Rectangle((rank-.45,i-.467),.90,.934,lw=.86,ec=G,fc='none'))
 a.set(xticks=[0,3,7,11,15],xticklabels=[1,4,8,12,16],xlim=(-.59,15.6),ylim=(15.65,-.6),yticks=[0,7,15],yticklabels=[1,8,16],xlabel='Geometry rank');a.grid(False);a.spines[['bottom','left']].set_visible(False)
 b.set_axis_off();b.set(xlim=(-.2,4),ylim=(4.54,-.57))
 for i,(tag,n) in enumerate(Counter(''.join(map(str,t)) for t in arr.reshape(-1,4)).most_common()):
  for j,v in enumerate(tag):b.plot(.11+(j%2)*.39,i-.176+(j//2)*.352,marker='s',ms=4.15,mec=B,mew=.55,mfc=B if v=='1' else W)
  b.text(.99,i,['All','Guide','None','Plain','P + G'][['1111','0100','0000','1000','1100'].index(tag)],fontsize=7.6,va='center')
  b.text(3.96,i,str(n),ha='right',va='center',fontsize=7.8,weight='bold')
  b.axhline(i+.49,c=S,lw=.51)
 note(b,.5,-.122,'256 commands',ha='center')
 for k,co,ls in [(0,G,'-'),(1,V,'--')]:
  for z in y[:,k,:,3]:c.plot(range(1,17),z,c=co,lw=.52,alpha=.36,ls=ls)
  c.plot(range(1,17),y[:,k,:,3].mean(0),lw=1.63,c=co,ls=ls)
 c.set(xticks=[1,4,8,12,16],yticks=[0,.5,1],xlabel='Candidates',xlim=(.7,16.25),ylim=(-.033,1.04));percent(c)
 note(c,.96,.34,'Geometry',G,ha='right');note(c,.96,.86,'Gated',V,ha='right')
 v=np.array([p['u'] for p in q['stops']]);d.axhspan(0,1,color=faint,lw=0);d.axhline(1,c=K,lw=.77)
 for z in v:d.plot(range(4),z,c=B,lw=.58,alpha=.23)
 d.plot(range(4),v.mean(0),c=K,marker='o',ms=3.42,lw=1.6)
 d.set(xticks=range(4),xticklabels=['P','T','B','TB'],xlabel='Execution arm',xlim=(-.17,3.17),ylim=(-.16,v.max()+.17))
 save(f,'03_dusk')
def reversal():
 p=data('spring');u=np.array(p['curves']);dlt=u[:,:,3]-u[:,:,0];x=p['grid'];q=u[:,:,0]-u[:,0:1,0];root=p['roots'];env=data('envelopes')
 f,a,b,c,d=four([('Absolute load','Mean peak (N)'),('Marginal load','Four − one (N)'),('Sign boundary','Initial effect (N)'),('Critical ratio','Eight reversals')],2.08)
 for j,(k,col,ls) in enumerate([(0,G,'-'),(3,B,'--')]):
  for z in u[:,:,k]:a.plot(x,z,lw=.48,c=col,ls=ls,alpha=.32)
  a.plot(x,u[:,:,k].mean(0),c=col,marker=['o','s'][j],ms=3.12,ls=ls,lw=1.7)
 for z in dlt:b.plot(x,z,c=B if z[-1]<0 else G,lw=.59,alpha=.59,marker='o',ms=1.65)
 b.fill_between(x,*p['ci95'],color=V,alpha=.17,lw=0);zero(b);b.plot(x,dlt.mean(0),c=K,lw=1.55,marker='s',ms=3.23)
 for v in (a,b):v.set(xticks=[1,7,13,25],xlim=(0,26),xlabel='Stiffness ratio')
 for i in range(12):
  c.plot([0,q[i,-1]],[dlt[i,0]]*2,lw=.6,c=ink(B,.37));c.scatter(q[i],np.tile(dlt[i,0],5),s=8,ec=B,fc=W,lw=.6)
  c.plot(q[i,-1],dlt[i,0],'D',ms=3.28,c=G if dlt[i,-1]>=0 else B)
 c.plot([0,.34],[0,.34],c=K,lw=1.18);c.set(xlim=(-.075,2.45),ylim=(-.021,.286),xticks=[0,1,2],yticks=[0,.1,.2],xlabel='One-draw rise (N)');fmt(c)
 note(c,.95,.98,'Below line\nsearch helps',ha='right',sz=6.95)
 ids=sorted([i for i in range(12) if dlt[i,-1]<0],key=lambda i:root[i]['numerical'] or 999)
 for j,i in enumerate(ids):
  z=root[i]
  if z['certified_bracket']:
   for dy,br,col in [(-.16,z['certified_bracket'],V),(.16,env[i]['coupled']['bracket'],G)]:d.plot(br,[j+dy,j+dy],c=col,lw=1.3,marker='|',ms=3.5,mew=.8)
  if z['numerical']:d.plot(z['numerical'],j,marker='D',ms=3.15,c=K)
  else:d.text(1.2,j,'Endpoints only',fontsize=7,va='center')
 d.set(ylim=(7.65,-.68),xlim=(.77,6.75),xticks=[1,3,5],yticks=range(8),yticklabels=[f'{i+1:02d}' for i in ids],xlabel='Ratio at zero')
 save(f,'04_reversal')
def information():
 r=data('boundaries');j=np.array(r['damping_pairs'])
 f,a,b,c,d=four([('Damping','Distributed gap (N)'),('Later read','Force contrast (N)'),('Earlier read','Same cases (N)'),('Exact queries','Worst-case width')],2.06)
 for q in j.reshape(-1,2,2):a.plot(*q.T,c=ink(B,.28),lw=.66)
 for k,m in enumerate(['o','D']):a.plot(*j[k::2].T,ls='',marker=m,ms=3.1,mfc=W if k==0 else V,mec=V,mew=.73)
 zero(a);vzero(a);a.set(xlabel='Local gap (N)',yticks=[0,.1,.2],ylim=(-.02,.23),xticks=[-2,-1,0]);fmt(a)
 dam=sorted(data('damper'),key=lambda s:s['actual'])
 for ax,k,n in [(b,'post',12),(c,'pre',31)]:
  for i,t in enumerate(dam):
   lo,hi=t['intervals'][k];col=V if lo*hi>0 else ink(B,.33)
   ax.vlines(i+1,lo,hi,lw=1.02,color=col);ax.plot(i+1,t['actual'],'.',ms=2.38,c=K)
  zero(ax);ax.set(xticks=[1,24,48],xlim=(0,49),xlabel='Device case',ylim=(-3.6,1),yticks=[-3,-2,-1,0,1])
  note(ax,.93,.102,f'{n}/48 strict',ha='right',weight='bold',sz=7.2)
 w=np.array(r['transport_widths'])
 for q in w:d.plot(range(3),q,c=B,lw=.54,alpha=.28,marker='o',ms=1.76)
 d.plot(range(3),np.median(w,0),c=K,lw=1.64,marker='s',ms=3.4)
 d.set(xlabel='Coordinates read',xticks=[0,1,2],ylim=(0,.76),yticks=[0,.3,.6]);fmt(d)
 note(d,.96,.963,'44 fixtures',ha='right',sz=7.1)
 save(f,'05_evidence')
