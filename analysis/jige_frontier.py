"""Knowledge-computation frontier: certified budget decisions over (reading coarseness, comparison price).
Row 'none' uses no physical knowledge at all (every loss in [0,1]). Sealed menus and revealed outcomes only."""
import json
from collections import defaultdict
import numpy as np
from analysis.jige_deep_analysis import cohorts, load, DESIGN, OUT, box, weights, decide, DEVICES, TOL
MULTS=(0.25,0.5,1,2,4,8,16,32,'none')
PRICES=tuple(round(x,3) for x in np.linspace(0,.30,31))
BROAD={'gpt-6-luna','claude-haiku-5-5'}
def main():
    fx={f['id']:f for f in load(DESIGN/'fixtures.json')['fixtures']}
    grid=defaultdict(lambda: np.zeros((len(MULTS),len(PRICES))))
    sel=defaultdict(lambda: np.zeros((len(MULTS),len(PRICES))))
    count=defaultdict(int); lam0=[]
    for c in cohorts():
        f=fx[c['task_id']]; _,W=weights(f,c['speeds'])
        group='broad' if c['model'] in BROAD else 'narrow'
        for d in DEVICES:
            risk=np.array(c['arms'][d]['risk'])
            for key in ('all',group,c['model']): count[key]+=1
            for i,m in enumerate(MULTS):
                boxes=[[0,1]]*8 if m=='none' else [box(f,s,d,m) for s in c['speeds']]
                for j,lam in enumerate(PRICES):
                    n,b=decide(W,boxes,lam); obj=risk+lam*np.arange(8)
                    for key in ('all',group,c['model']):
                        grid[key][i,j]+=b<=TOL; sel[key][i,j]+=abs(obj[n-1]-obj.min())<TOL
            # smallest price at which budget one is certified with no physical knowledge
            lam0.append(max((W[n]-W[0]).clip(min=0).sum()/n for n in range(1,8)))
    out=dict(multipliers=[str(m) for m in MULTS],prices=PRICES,
             exact={k:(v/count[k]).tolist() for k,v in grid.items()},
             selected_optimal={k:(v/count[k]).tolist() for k,v in sel.items()},counts=dict(count),
             knowledge_free_price=dict(values=lam0,median=float(np.median(lam0)),max=float(max(lam0))),
             note='lambda_0 = max_n TV(p_n,p_1)/(n-1); for lambda >= lambda_0 budget one is optimal in every world.')
    (OUT/'frontier.json').write_text(json.dumps(out,indent=1)+'\n',encoding='utf-8')
    a=np.array(out['exact']['all'])
    print('rows mult, cols price 0,.05,.1,.2,.3');
    for i,m in enumerate(MULTS): print(m,[round(a[i,j],3) for j in (0,5,10,20,30)])
    print('lambda0 median/max',out['knowledge_free_price']['median'],out['knowledge_free_price']['max'])
    for g in ('broad','narrow'): print(g,[round(x,3) for x in np.array(out['exact'][g])[[2,7,8]][:, [0,4,10,30]].ravel()])
if __name__=='__main__':main()
