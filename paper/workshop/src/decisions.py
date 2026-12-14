"""Rank-dependent information, operating budgets and transfer."""
from figures import *
def cam():
 q=data('cam');ss=data('cams');x=np.linspace(.80,1.82,448)
 f,a,b,c,d=four([('Two mountings','Added force / A'),('Hidden work','Work gap / (Ax₀)'),('Budget effect','Late contrast (N)'),('Feasibility','Peak / force cap')],2.1)
 tracks=[]
 for s in ss:
  curves=[]
  for j,g in enumerate(s['onsets']):
   h=s['travel'];u=np.clip((x-g)/h,0,1);y=u*u*(3-2*u);w=h*(u**3-.5*u**4)+np.maximum(0,x-g-h)
   curves.append([y,w]);a.plot(x,y,c=[G,B][j],lw=.54,ls=['-','--'][j],alpha=.37)
   a.plot(s['measure_at'][j],[-.092,1.09][j],'|',c=V,ms=3.6,mew=.5)
  tracks.append(curves);b.plot(x,curves[0][1]-curves[1][1],lw=.56,alpha=.5,c=V)
 mu=np.mean(tracks,axis=0)
 for j in range(2):a.plot(x,mu[j,0],c=[G,B][j],ls=['-','--'][j],lw=1.52)
 b.plot(x,mu[0,1]-mu[1,1],c=K,lw=1.48)
 for p in (a,b):p.set(xlim=(.81,1.81),xticks=[1,1.35,1.7],xlabel='Penetration x/x₀')
 a.set(ylim=(-.155,1.15),yticks=[0,.5,1]);b.set(ylim=(-.018,.42),yticks=[0,.2,.4]);fmt(a);fmt(b)
 note(b,.032,.946,'ΔW = A(g₂ − g₁)',sz=8.15)
 c.axhspan(-.02,.02,fc=S,lw=0);c.axvspan(-.02,.02,fc=S,lw=0);zero(c);vzero(c)
 for _,pool,_,v,w,rev,cert in q['pairs']:
  col=B if pool=='natural' else G
  c.scatter(v,w,s=14 if pool=='natural' else 17,ec=col,fc=col if cert else W,lw=.62,marker='o' if pool=='natural' else '^',alpha=.92,zorder=4 if cert else 3)
 c.set(xlim=(-6.4,.73),ylim=(-.63,.615),yticks=[-.5,0,.5],xticks=[-6,-3,0],xlabel='Early contrast (N)');fmt(c)
 r=np.array(q['command_ratios'])
 for i,col,m in [(0,V,'x'),(1,B,'o')]:
  v=r[r[:,2]==i];d.plot(*v[:,:2].T,ls='',marker=m,mfc='none',mec=col,ms=2.93,mew=.52,alpha=.55)
 d.axhline(1,c=K,lw=.88);d.axvline(1,c=K,lw=.88)
 d.set(xlim=(.964,1.477),ylim=(.59,2.08),xticks=[1,1.2,1.4],yticks=[.7,1,1.5,2],xlabel='Depth / seat')
 save(f,'09_cam')
def budget():
 q=data('cam_decisions');rr=sorted([r for r in q['cases'] if r['menu']=='natural'],key=lambda s:(s['scene'],s['mode']))
 f,a,b,c=strip([(.54,3.42,'Same first reading, different budgets','True minimum in each mounting pair'),(3.88,5.14,'Read order','Cumulative reads'),(5.56,6.9,'Price in force','Peak change (N)')],2.24)
 a.set_axis_off();a.set(xlim=(-.57,17.57),ylim=(6.08,-.75))
 for j in range(18):
  subset=rr[6*j:6*j+6]
  if not j%2:a.add_patch(Rectangle((j-.49,-.55),.98,6.42,fc=faint,lw=0))
  for k in range(3):
   y=k*2.29
   if subset[k]['reference_min']==subset[k+3]['reference_min']:a.add_patch(Rectangle((j-.437,y-.446),.874,1.872,fc=ink(V,.10),ec=V,lw=.77,ls='--'))
   else:a.plot([j,j],[y+.27,y+.70],c=G,lw=.72)
   for h in [0,1]:
    dd=subset[k+3*h];yy=y+h*.976
    if not dd['certified']:a.plot(j,yy,marker='s',ms=7.31,c=K)
    a.text(j,yy,str(dd['reference_min']),va='center',ha='center',fontsize=7.55,weight='bold',c=W if not dd['certified'] else B if h==0 else V)
  if j%3==0 or j==17:a.text(j,6.59,str(j+1),ha='center',va='center',fontsize=7.6)
 for k in range(3):
  a.text(-1.69,k*2.29+.475,['0.4','0.8','1.2'][k],fontsize=7.18,weight='bold',ha='right',va='center')
  for j in range(2):a.text(-.85,k*2.29+j*.976,['E','L'][j],color=[B,V][j],fontsize=7.55,ha='right',va='center')
  if k<2:a.axhline(k*2.29+1.633,color=S,lw=.54)
 note(a,.5,-.132,'Reset',ha='center')
 costs=np.array([r['reads'] for r in rr]).reshape(18,6,2).sum(1)
 for j,col,m in [(1,B,'s'),(0,V,'o')]:
  y=costs[:,j].cumsum();b.plot(range(1,19),y,c=col,marker=m,ms=2.53,mfc=W,mew=.75,lw=1.22)
  b.text(17.9,y[-1]+11.2,str(y[-1]),fontsize=7.45,ha='right',weight='bold',c=col)
 b.set(xlim=(0,19),ylim=(0,244),xticks=[1,9,18],yticks=[0,100,200],xlabel='Reset');b.text(2,223,'−47.2%',weight='bold',va='top',fontsize=7.6,color=V)
 delta=np.array([r['delta_N'] for r in rr]).reshape(18,6)
 for i,row in enumerate(delta,1):
  c.vlines(i,row.min(),row.max(),lw=.91,color=S)
  for j,z in enumerate(row):c.plot(i,z,marker='o' if j<3 else '^',ms=3,mfc=W if j<3 else V,mec=B if j<3 else V,mew=.58)
 c.axhline(delta.mean(),c=G,ls='--',lw=1.17);zero(c)
 c.set(xlim=(0,19),ylim=(-.55,.693),yticks=[-.4,0,.4],xticks=[1,9,18],xlabel='Reset');fmt(c)
 note(c,.96,.95,'+0.058 N',ha='right',sz=7.17,weight='bold')
 save(f,'10_decisions')
if __name__=='__main__':
 cam();budget()
