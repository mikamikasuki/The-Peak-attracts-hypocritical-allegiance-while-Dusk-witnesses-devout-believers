"""Within-task breadth test and reach of the depth law at the operating price (archived sealed menus; nested window-coupled widths)."""
import json, numpy as np
from collections import defaultdict
from scipy.stats import spearmanr
L=lambda p:json.load(open(p,encoding='utf8'))
cases=L('processed_data/cross_model_confirmatory/openai/score.json')['cases']+L('processed_data/cross_model_confirmatory/anthropic/cohorts/main/score.json')['cases']
fx={f['id']:f for f in L('preregistrations/cross_model_confirmatory/fixtures.json')['fixtures']}
fc=L('processed_data/jige_analysis/frontier_coupled.json')
co={(r['slot'],r['device']):r['window'] for r in fc['coarsest']}
rows=[]
for c in cases:
    span=(max(c['speeds'])-min(c['speeds']))/fx[c['task_id']]['v0']
    for dev,a in c['arms'].items():
        R=np.array(a['risk'],float)
        if len(R)!=8: print('len',len(R)); continue
        n0=int(np.argmin(R+1e-12*np.arange(8)))+1
        def nst(l): J=R+l*np.arange(8); return int(np.flatnonzero(J<=J.min()+1e-12)[0])+1
        toppass=R[7]==0
        t=int(np.sum(R>1e-12)) if toppass else None  # p_n^T f>0 iff n<=t
        w=co.get((c['slot_id'],dev)); w=0 if w is None else float(w)
        rows.append(dict(task=c['task_id'],role=c['role'],dev=dev,model=c['model'],span=span,n0=nst(0),n45=nst(0.045),toppass=toppass,t=t,w=w))
print('pairs',len(rows))
tp=[r for r in rows if r['toppass']]
print('top passes in',len(tp),'; n*0==t+1:',sum(r['n0']==r['t']+1 for r in tp),'; n*_.045==t+1:',sum(r['n45']==r['t']+1 for r in tp), '; n*_.045 among all pairs equal t+1:',sum(r['toppass'] and r['n45']==r['t']+1 for r in rows))
print('top fails:',len(rows)-len(tp),'n*0 dist when top fails',np.bincount([r['n0'] for r in rows if not r['toppass']]))
# depth-law predicted optimum at 0.045 regardless: mismatches
mm=[(r['t'],r['n45']) for r in tp if r['n45']!=r['t']+1]
from collections import Counter; print('mismatch (t,n45):',Counter(mm).most_common(8))
# within-task correlation
for key in ['n0','w']:
    rhos=[];num=0;den=0
    g=defaultdict(list)
    for r in rows: g[(r['task'],r['dev'])].append(r)
    for k,v in g.items():
        x=[r['span'] for r in v]; y=[r[key] for r in v]
        if len(set(y))>1 and len(set(x))>1: rhos.append(spearmanr(x,y).statistic)
    rhos=np.array(rhos)
    print(key,'within task-receiver groups with variation',len(rhos),'mean rho %.3f'%rhos.mean(),'pos',int((rhos>0).sum()),'neg',int((rhos<0).sum()))
    # permutation test: permute span within groups, stat = mean rho
    rng=np.random.default_rng(0); grp=[v for v in g.values() if len(set(r[key] for r in v))>1]
    obs=rhos.mean(); cnt=0;B=2000
    for b in range(B):
        s=[]
        for v in grp:
            x=rng.permutation([r['span'] for r in v]); y=[r[key] for r in v]
            if len(set(x))>1: s.append(spearmanr(x,y).statistic)
        if abs(np.mean(s))>=abs(obs): cnt+=1
    print('  perm p (two-sided, %d)'%B,(cnt+1)/(B+1))
# task-cluster: per task mean over receivers
