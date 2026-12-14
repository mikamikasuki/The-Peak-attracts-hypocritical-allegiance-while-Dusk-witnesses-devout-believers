"""One menu property, three consequences: per-route law linking menu support, value of search,
physical reversal and required knowledge (descriptive over 8 routes; units are tasks)."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[1]; A=ROOT/'processed_data/jige_analysis'
L=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
fx={f['id']:f for f in L(ROOT/'preregistrations/cross_model_confirmatory/fixtures.json')['fixtures']}
S=L(A/'support_decomposition.json'); P=L(A/'precision_sweep.json'); PS=L(A/'price_sweep.json')
cases=L(ROOT/'processed_data/cross_model_confirmatory/openai/score.json')['cases']+L(ROOT/'processed_data/cross_model_confirmatory/anthropic/cohorts/main/score.json')['cases']
win=json.loads((A/'speed_windows.json').read_text())
rows={}
for m in dict.fromkeys(c['model'] for c in cases):
    cs=[c for c in cases if c['model']==m]
    nat=[c for c in cs if c['role']=='natural']
    span=np.median([(max(c['speeds'])-min(c['speeds']))/fx[c['task_id']]['v0'] for c in cs])
    # fraction of menus with at least one command on each side of the crush seating speed
    straddle=np.mean([min(c['speeds'])/fx[c['task_id']]['v0']<win[c['task_id']]['crush'][0]<=max(c['speeds'])/fx[c['task_id']]['v0'] for c in cs])
    sd=[r for r in S['rows'] if r['model']==m]
    natr=[r for r in sd if r['role']=='natural']
    co=[v['coarsest'] for k,v in P['coarsest'].items() if v['model']==m]
    price=PS['by_model'][m]
    rows[m]=dict(menus=len(cs),median_span=float(span),straddles_crush_seat=float(straddle),
        natural_winner_flip=float(np.mean([r['winner_flips'] for r in natr])),
        natural_two_sided_given_flip=float(np.mean([r['observed'] for r in natr if r['winner_flips']])) if any(r['winner_flips'] for r in natr) else None,
        natural_reversal=float(np.mean([r['observed'] for r in natr])),
        all_reversal=float(np.mean([r['observed'] for r in sd])),
        mean_optimal_budget={k:price[k]['optimal_budget_sum']/price[k]['comparisons'] for k in ('0.000','0.045','0.100')},
        centred_box_certified_at={str(mu):float(np.mean([v['coarsest'] is not None and v['coarsest']>=mu for v in P['coarsest'].values() if v['model']==m])) for mu in (1,8,32)},
        median_coarsest=float(np.median([c if c is not None else 0 for c in co])))
keys=list(rows)
span=[rows[k]['median_span'] for k in keys]
out=dict(routes=rows,spearman_vs_span={q:spearmanr(span,[f(rows[k]) for k in keys]).statistic for q,f in dict(
    mean_optimal_budget_0=lambda r:r['mean_optimal_budget']['0.000'],natural_reversal=lambda r:r['natural_reversal'],
    all_reversal=lambda r:r['all_reversal'],centred_box_certified_at_32x=lambda r:r['centred_box_certified_at']['32'],straddle=lambda r:r['straddles_crush_seat']).items()},
    note='8 routes; rank correlations are descriptive, not tests over independent units.')
(A/'route_law.json').write_text(json.dumps(out,indent=1)+'\n',encoding='utf-8')
for k in keys:
    r=rows[k];print(f"{k:18s} span {r['median_span']:.3f} straddle {r['straddles_crush_seat']:.2f} flip {r['natural_winner_flip']:.2f} natrev {r['natural_reversal']:.3f} allrev {r['all_reversal']:.3f} n*0 {r['mean_optimal_budget']['0.000']:.2f} n*.045 {r['mean_optimal_budget']['0.045']:.2f} cert1 {r['centred_box_certified_at']['1']:.2f} cert32 {r['centred_box_certified_at']['32']:.2f}")
print(out['spearman_vs_span'])
