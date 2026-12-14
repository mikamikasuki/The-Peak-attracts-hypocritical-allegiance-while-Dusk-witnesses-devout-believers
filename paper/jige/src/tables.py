"""Appendix tables generated from processed_data/jige_analysis (no hand-typed numbers)."""
import json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[3]; A=R/'processed_data/jige_analysis'; O=R/'paper/jige/sections/tables.tex'
L=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
ROUTES=['gpt-6-luna','gpt-6.1-terra','gpt-6.2-sol','gpt-6.2-astra','claude-haiku-5-5','claude-sonnet-5-5','claude-opus-5-5','claude-fable-5-2']
SHORT=dict(zip(ROUTES,['GPT-6 Luna','GPT-6.1 Terra','GPT-6.2 Sol','GPT-6.2 Astra','Claude Haiku 5.5','Claude Sonnet 5.5','Claude Opus 5.5','Claude Fable 5.2']))
S=L(A/'support_decomposition.json'); RL=L(A/'route_law.json')['routes']; P=L(A/'precision_sweep.json'); F=L(A/'frontier.json'); PS=L(A/'price_sweep.json'); FC=L(A/'frontier_coupled.json'); TC=L(A/'theory_checks.json'); JC=FC['prices'].index(0.045)
out=[]
# Table 1: support decomposition per route and stratum
roles=[('natural','N'),('reversal_support','E'),('excluded','X'),('critical','C')]
out.append(r'''\begin{table}[h]\centering\small
\caption{Support decomposition of every valid menu (\cref{thm:support}). Each cell: menus / winner flips / flips with a pass where the winner fails / flips with two-sided support. The last count equals the observed reversals in every cell.}
\label{tab:support}
\begin{tabular}{l''' + 'c'*4 + r'''c}\toprule
Route & Natural N & Support E & Excluded X & Critical C & Reversals\\\midrule''')
for r in ROUTES:
    cells=[]; tot=0
    for role,_ in roles:
        q=[x for x in S['rows'] if x['model']==r and x['role']==role]
        fl=sum(x['winner_flips'] for x in q); pp=sum(x['winner_flips'] and x['pass_where_winner_fails'] for x in q); tw=sum(x['theorem_predicts'] for x in q)
        assert tw==sum(x['observed'] for x in q); tot+=tw
        cells.append(f'{len(q)}/{fl}/{pp}/{tw}')
    out.append(f"{SHORT[r]} & "+' & '.join(cells)+f' & {tot}\\\\')
out.append(r'\midrule All & '+' & '.join(f"{sum(1 for x in S['rows'] if x['role']==ro)}/{sum(x['winner_flips'] for x in S['rows'] if x['role']==ro)}/{sum(x['winner_flips'] and x['pass_where_winner_fails'] for x in S['rows'] if x['role']==ro)}/{sum(x['observed'] for x in S['rows'] if x['role']==ro)}" for ro,_ in roles)+f" & {sum(x['observed'] for x in S['rows'])}\\\\\\bottomrule\\end{{tabular}}\\end{{table}}")
# Table 2: route law
out.append(r'''\begin{table}[h]\centering\small
\caption{Menu breadth, computation and knowledge per route. Span: median (max$-$min)/reference speed. Straddle: share of menus with commands on both sides of the seating speed. $\bar n^*$: mean revealed optimal budget at price $\lambda$. Cert.$_{w}$: share of budget decisions certified exactly by window-coupled \jige{} on nested cells at width $w$ ($\lambda=0.045$).}
\label{tab:routelaw}
\begin{tabular}{lcccccccc}\toprule
Route & Span & Straddle & Nat.\ rev. & All rev. & $\bar n^*_{0}$ & $\bar n^*_{0.045}$ & Cert.$_{1\times}$ & Cert.$_{32\times}$\\\midrule''')
for r in ROUTES:
    q=RL[r]
    out.append(f"{SHORT[r]} & {q['median_span']:.3f} & {q['straddles_crush_seat']:.2f} & {q['natural_reversal']:.3f} & {q['all_reversal']:.3f} & {q['mean_optimal_budget']['0.000']:.2f} & {q['mean_optimal_budget']['0.045']:.2f} & {FC['window'][r][2][JC]:.3f} & {FC['window'][r][7][JC]:.3f}\\\\")
out.append(r'\bottomrule\end{tabular}\end{table}')
# Table 3: precision sweep
out.append(r'''\begin{table}[h]\centering\small
\caption{Reading-width sweep over all 1,530 menu--receiver budget decisions at $\lambda=0.045$. Every static reading (trigger, stiffness ratio, plateau) is re-quantised at the stated multiple of its calibrated step; the sealed menus and revealed outcomes are unchanged. Left: per-command boxes on cells centred at the rounded reading, as sealed. Right: nested (floor-anchored dyadic) cells, per-command boxes and window coupling; nested certificates are monotone in width for every decision.}
\label{tab:precision}
\begin{tabular}{lccccc|ccc}\toprule
 & \multicolumn{5}{c|}{Centred cells, boxes} & \multicolumn{3}{c}{Nested cells}\\
Width & Exact & Near & Sel.\ opt. & Sign res. & Wrong & Box exact & Window exact & Window sel.\ opt.\\\midrule''')
for m,v in P['sweep'].items():
    nb=TC['sweep']['box'][m]; nw=TC['sweep']['window'][m]
    out.append(f"{m}$\\times$ & {v['exact']} & {v['near']} & {v['selected_optimal']} & {v['sign_resolved']} & {v['wrong_bound']+v['wrong_sign']} & {nb['0.045|exact']} & {nw['0.045|exact']} & {nw['0.045|selected_optimal']}\\\\")
out.append(r'\bottomrule\end{tabular}\end{table}')
# Table 4: frontier
keep=[i for i,x in enumerate(FC['prices']) if abs(x-.045)>1e-9]; pr=[FC['prices'][i] for i in keep]; cols=[0,1,3,5,10,15,20,25,28,29,30]
out.append(r'''\begin{table}[h]\centering\small
\caption{Window-coupled \jige{} frontier on nested cells: percentage of the 1,530 decisions certified exactly, by reading width (rows) and price per comparison (columns). ``None'' gives every command the response interval $[0,1]$.}
\label{tab:frontier}
\begin{tabular}{l'''+'c'*len(cols)+r'''}\toprule
Width $\backslash\ \lambda$ & '''+' & '.join(f'{pr[j]:.2f}' for j in cols)+r'\\\midrule')
z=np.array(FC['window']['all'])[:,keep]
for i,m in enumerate(FC['widths']):
    lab='none' if m=='none' else f'{m}$\\times$'
    out.append(lab+' & '+' & '.join(f'{100*z[i,j]:.1f}' for j in cols)+r'\\')
out.append(r'\bottomrule\end{tabular}\end{table}')
O.parent.mkdir(parents=True, exist_ok=True)
O.write_text('\n'.join(out)+'\n',encoding='utf-8'); print('written',O)
