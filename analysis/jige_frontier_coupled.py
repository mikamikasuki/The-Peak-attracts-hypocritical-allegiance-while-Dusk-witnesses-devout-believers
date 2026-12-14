"""Window-coupled JiGE frontier on nested (dyadic, floor-anchored) reading cells; box JiGE on the same cells for comparison."""
import json
from collections import defaultdict
import numpy as np
import analysis.jige_deep_analysis as jd
from analysis.jige_theory_checks import window_ranges, patterns, decide_patterns, box_nested
WIDTHS=(0.25,0.5,1,2,4,8,16,32,'none'); PRICES=tuple(sorted(set(round(x,3) for x in np.linspace(0,.30,31))|{0.045})); TOL=1e-9
BROAD={'gpt-6-luna','claude-haiku-5-5'}
def main():
    fx={f['id']:f for f in jd.load(jd.DESIGN/'fixtures.json')['fixtures']}
    acc={k:defaultdict(lambda: np.zeros((len(WIDTHS),len(PRICES)))) for k in ('window','box')}; cnt=defaultdict(int); J=PRICES.index(0.045); coarse=[]
    for c in jd.cohorts():
        f=fx[c['task_id']]; _,W=jd.weights(f,c['speeds']); u=[s/f['v0'] for s in c['speeds']]
        keys=('all','broad' if c['model'] in BROAD else 'narrow',c['model'])
        for d in jd.DEVICES:
            for k in keys: cnt[k]+=1
            ok={'window':[], 'box':[]}
            for i,m in enumerate(WIDTHS):
                if m=='none':
                    P=np.array([[int(b) for b in format(x,'08b')] for x in range(256)],float); boxes=[[0,1]]*8
                else:
                    lr,hr,_=window_ranges(f,d,m); P=patterns(u,lr,hr); boxes=[box_nested(f,s,d,m) for s in c['speeds']]
                for j,lam in enumerate(PRICES):
                    _,bw=decide_patterns(W,P,lam); _,bb=jd.decide(W,boxes,lam)
                    for k in keys: acc['window'][k][i,j]+=bw<=TOL; acc['box'][k][i,j]+=bb<=TOL
                    if j==J and m!='none': ok['window'].append(bw<=TOL); ok['box'].append(bb<=TOL)
            rec=dict(model=c['model'],slot=c['slot_id'],device=d)
            for kind,v in ok.items():
                best=None
                for m,x in zip(WIDTHS,v):
                    if x: best=m
                    else: break
                rec[kind]=best
            coarse.append(rec)
    out=dict(widths=[str(m) for m in WIDTHS],prices=PRICES,counts=dict(cnt),
             window={k:(v/cnt[k]).tolist() for k,v in acc['window'].items()},box={k:(v/cnt[k]).tolist() for k,v in acc['box'].items()},
             coarsest=coarse,note='nested cells k*s*m..(k+1)*s*m; window-coupled worlds use the admissible-window shape with independent edge ranges (outer bound).')
    (jd.OUT/'frontier_coupled.json').write_text(json.dumps(out)+'\n',encoding='utf-8')
    a=np.array(out['window']['all']); b=np.array(out['box']['all'])
    for i,m in enumerate(WIDTHS): print(m,[round(a[i,j],3) for j in (0,1,4,10,20,28,29)],'box',[round(b[i,j],3) for j in (0,1,4,29)])
if __name__=='__main__':main()
