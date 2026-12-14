from .base import *
def ambiguity():
 f=page("Which ambiguity survives the next reading?","DISSIPATION     /     TRANSPORT",6.55)
 a=ax(f,[.084,.586,.37,.281],"A   Dissipation stage","both")
 b=ax(f,[.595,.586,.385,.281],"B   What the earlier read resolves","y")
 c=ax(f,[.084,.103,.896,.324],"C   Width under optimal static queries","y")
 ds=get('spatial_dissipation_crossover/score.json');rr=[];pairs=[]
 for j,r in enumerate(ds['scenes']):
  row={p['label']:p for p in r['outcomes'] if p['grid']==.000125 and p['ratio']==25 and not p['active'] and p['selector']=='target'}
  for h in ['low','high']:
   x,y=[row[t+'_'+h] for t in ('stage','distributed')];rr.extend([x,y])
   pairs.append([x['actual'],y['actual']])
 pairs=np.array(pairs)
 for x,y in pairs.reshape(-1,2,2):a.plot([x[0],y[0]],[x[1],y[1]],c=S,lw=.85)
 for j in (0,1):a.scatter(*pairs[j::2].T,marker=['o','D'][j],fc=W if not j else V,ec=V,lw=.97,s=25,zorder=3)
 hzero(a);a.axvline(0,color=K,lw=1)
 a.set(xlabel='Stage-local damping contrast  (N)',ylabel='Distributed contrast  (N)')
 key(a,[('Low',V,'o','',True),('High',V,'D','',False)],loc='upper left')
 rr.sort(key=lambda u:u['actual']);counts=[]
 for j,k in enumerate(['post','pre']):
  x=np.arange(48)+1;bounds=np.array([r['intervals'][k] for r in rr]);counts.append(sum(bounds[:,0]*bounds[:,1]>0))
  b.vlines(x+[-.16,.16][j],*bounds.T,color=[tint(B,.36),V][j],lw=[1.61,.85][j])
 hzero(b);b.plot(x,[r['actual'] for r in rr],'o',c=K,ms=2.5)
 b.set(xlabel='Device cases ordered by measured contrast',ylabel='Four minus one  (N)',xticks=[1,12,24,36,48])
 assert counts==[12,31]
 key(b,[('Later  12/48',tint(B,.45),'','-',False),('Earlier  31/48',V,'','-',False)],loc='lower right')
 t=get('inference_response_theory/verification.json')
 widths=np.array([[q['queried_static_budgets'][str(j)][0] for j in range(3)] for q in t['fixtures']])
 assert len(widths)==44 and (np.diff(widths,axis=1)<1e-9).all()
 for w in widths:c.plot([0,1,2],w,c=B,lw=.64,alpha=.26,marker='o',ms=2.35)
 c.plot([0,1,2],np.median(widths,axis=0),c=K,lw=2,marker='D',ms=4)
 c.set(xlabel='Exact coordinates queried',xticks=[0,1,2],ylabel='Worst-reply width',xlim=(-.07,2.09),ylim=(0,None))
 note(c,.97,.96,'44 synthetic fixtures',ha='right',weight='bold')
 note(c,.97,.855,'3,294 LP–transport checks',ha='right')
 put('boundaries',dict(damping_pairs=pairs,strict=counts,transport_widths=widths));save(f,'11_bounds')
def history():
 f=page('When a reading can still change the decision','CALIBRATION     /     DEADLINES',3.12)
 a=ax(f,[.181,.15,.793,.66],'A   Unique first readings, in reset order within each fixture',None)
 a.set_axis_off();a.set(xlim=(-.65,24.55),ylim=(4.23,-.76))
 logs=[]
 for i,(n,method,label) in enumerate([('panda_rank_probe_swap','paired_affine','Paired'),('panda_probe_transfer','phase_joint','Partial dose'),('panda_shared_probe','full_pilot','Full pilots'),('panda_phase_split','short','Short pilots')]):
  src=get(n+('/evaluation.json' if i==3 else '/score.json'))['cases']
  rows=[[[r.get('oracle',r.get('oracle_preference'))[k] for k in ['velocity','depth']],[r['methods'][method]['ranks'][k]['preference'] for k in ['velocity','depth']]] for r in src]
  cnt=[0,0];logs.append([n,rows])
  a.text(-1.02,i,label,ha='right',va='center',fontsize=8.5,weight='bold')
  for j,(truth,pred) in enumerate(rows):
   if set(truth)=={'early','late'}:
    cnt[1]+=1;hit=truth==pred;cnt[0]+=int(hit)
    a.add_patch(Rectangle((j-.435,i-.389),.87,.778,lw=1.06,ec=G if hit else V,fc=tint(G,.145) if hit else W))
   for m,xx in enumerate((pred,truth)):
    for k,z in enumerate(xx):
     pos=j+(k-.5)*.375;yy=i+(m-.5)*.37
     if z:a.plot(pos,yy,marker='^' if z=='early' else 's',mfc=B if m else W,mec=B,ms=3.85,mew=.68)
     else:a.plot(pos,yy,'.',ms=1.96,c=tint(K,.55))
  a.text(24.05,i,f'{cnt[0]}/{cnt[1]}',ha='left',va='center',fontsize=8.7,weight='bold')
  a.plot([-.5,23.5],[i+.5]*2,c=S,lw=.49)
  print(n,cnt)
 for j in range(24):a.text(j,-.69,str(j+1),ha='center',va='center',fontsize=7.5,color=M)
 note(a,.0,.013,'Columns within a cell    V   D        Upper    forecast        Lower    revealed        ▲   early       ■   late       ·   tie',size=8.2)
 put('history', dict(preferences=logs));save(f,'12_history')
