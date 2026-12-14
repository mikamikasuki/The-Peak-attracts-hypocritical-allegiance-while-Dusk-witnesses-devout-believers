"""JiGE deep analysis of the two-provider confirmation (no new model calls, no new dynamics).

Inputs are the sealed scores and reveals of both cohorts. Outputs go to processed_data/jige_analysis/.

1. support    exact support decomposition of every menu (Theorem: two-sided support), per route and stratum
2. windows    exact admissible speed windows of every fixture and receiver (energy-window theorem)
3. precision  knowledge-precision sweep: certification of the budget decision as the static readings coarsen
4. price      comparison-price sweep: revealed optimal budget and certified decisions versus lambda
5. knowledge  per-menu coarsest reading precision that still certifies the budget decision
"""
from collections import Counter, defaultdict
from itertools import combinations
from math import fsum, sqrt, inf
from pathlib import Path
import json

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'processed_data/cross_model_confirmatory'
OUT = ROOT/'processed_data/jige_analysis'
DESIGN = ROOT/'preregistrations/cross_model_confirmatory'
EPS, TOL, STEPS = .10, 1e-9, dict(trigger=.006, hardness=.02, plateau=.010)
MULTIPLIERS = (0.25, 0.5, 1, 2, 4, 8, 16, 32)
PRICES = tuple(np.round(np.linspace(0, .20, 41), 4))
DEVICES = ('hardening', 'crush')


def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def cohorts():
    out = []
    for prov, folder in (('openai', BASE/'openai'), ('anthropic', BASE/'anthropic/cohorts/main')):
        s, r = load(folder/'score.json'), load(folder/'reveal.json')
        rv = {c['slot_id']: c for c in r['cases']}
        for c in s['cases']:
            out.append(dict(c, provider=prov, outcomes=rv[c['slot_id']]['outcomes']))
    return out


# ---------- physics (energy window, written from the closed form) ----------
def force(x, g, val, h, dev):
    if x <= g:
        return x
    if dev == 'hardening':
        return g+val*(x-g)
    m = min((x-g)/h, 1.)
    return g*(1-m)+val*m


def work(x, g, val, h, dev):
    y = max(0., x-g)
    if not y:
        return x*x/2
    if dev == 'hardening':
        return g*g/2+g*y+val*y*y/2
    t = min(y, h)
    return g*g/2+g*t+(val-g)*t*t/(2*h)+max(y-h, 0.)*val


def window(f, dev, g=None, val=None):
    """Exact admissible normalized-speed window [u_lo, u_hi] for true (or given) parameters."""
    g = f['trigger'] if g is None else g
    val = (f['hardness'] if dev == 'hardening' else f['plateau']) if val is None else val
    lo = sqrt(2*work(f['seat'], g, val, f['width'], dev))
    cap = f['cap']
    if dev == 'hardening':
        hi = cap if cap <= g else sqrt(g*g+(cap*cap-g*g)/val)
    else:
        hi = cap if cap < g else inf
    return lo, hi


def band(x, step):
    c = round(x/step)*step
    return c-step/2, c+step/2


def box(f, speed, dev, mult):
    """Calibrated loss box under readings coarsened by `mult` (same construction as the sealed forecast)."""
    u = speed/f['v0']
    gl, gh = band(f['trigger'], STEPS['trigger']*mult)
    key = 'hardness' if dev == 'hardening' else 'plateau'
    vl, vh = band(f[key], STEPS[key]*mult)
    if dev == 'crush':
        vh = min(vh, gl-1e-9)
        vl = max(vl, 1e-6)
    gl = max(gl, 1e-6)
    h = f['width']
    least, most = ((gh, vl), (gl, vh)) if dev == 'hardening' else ((gl, vl), (gh, vh))
    E = u*u/2

    def rest(p):
        return brentq(lambda x: work(x, p[0], p[1], h, dev)-E, 0., 6., xtol=1e-13)
    depth = [rest(most)-TOL, rest(least)+TOL]
    if dev == 'hardening':
        peak = [force(depth[0], *least, h, dev)-TOL, force(depth[1], *most, h, dev)+TOL]
    else:
        peak = [min(depth[0], gl)-TOL, min(depth[1], gh)+TOL]
    sure = depth[0] >= f['seat'] and peak[1] <= f['cap']
    can = depth[1] >= f['seat'] and peak[0] <= f['cap']
    return [int(not can), int(not sure)]


def weights(f, speeds):
    rank = sorted(range(len(speeds)), key=lambda i: (round(abs(speeds[i]-f['v0']), 12), i))
    W = []
    for n in range(1, len(speeds)+1):
        sub = list(combinations(rank, n))
        W.append([sum(q[0] == i for q in sub)/len(sub) for i in range(len(speeds))])
    return rank, np.array(W)


def rng(w, boxes):
    b = [sorted((a*lo, a*hi)) for a, (lo, hi) in zip(w, boxes)]
    return fsum(x[0] for x in b), fsum(x[1] for x in b)


def decide(W, boxes, lam):
    reg = []
    for i, w in enumerate(W):
        reg.append(max(rng(w-v, boxes)[1]+lam*(i-j) for j, v in enumerate(W)))
    n = min(range(len(W)), key=lambda i: (round(reg[i], 12), i))
    return n+1, reg[n]


def sign_box(lo, hi):
    if lo > EPS+TOL:
        return 1
    if hi < -EPS-TOL:
        return -1
    if lo >= -EPS-TOL and hi <= EPS+TOL:
        return 0
    return None


# ---------- analyses ----------
def support_decomposition(cases, fx):
    rows = []
    for c in cases:
        L = {d: [o['primary']['loss'] for o in c['outcomes'][d]] for d in DEVICES}
        w = c['rank'][0]
        flip = L['hardening'][w] != L['crush'][w]
        fail_arm = 'hardening' if L['hardening'][w] else 'crush'
        pass_arm = 'crush' if fail_arm == 'hardening' else 'hardening'
        pass_in_fail_arm = any(x == 0 for x in L[fail_arm])
        fail_in_pass_arm = any(x == 1 for x in L[pass_arm])
        D = {d: L[d][w]-np.mean(L[d]) for d in DEVICES}
        theorem = flip and pass_in_fail_arm and fail_in_pass_arm
        rows.append(dict(slot=c['slot_id'], provider=c['provider'], model=c['model'], task=c['task_id'], role=c['role'],
                         winner_flips=bool(flip), orientation=f'{fail_arm}_fails' if flip else None,
                         pass_where_winner_fails=bool(flip and pass_in_fail_arm),
                         fail_where_winner_passes=bool(flip and fail_in_pass_arm),
                         theorem_predicts=bool(theorem), observed=bool(c['reversal']),
                         D_hardening=float(D['hardening']), D_crush=float(D['crush']),
                         n_hard_fail=int(sum(L['hardening'])), n_crush_fail=int(sum(L['crush']))))
    assert all(r['theorem_predicts'] == r['observed'] for r in rows), 'two-sided support theorem violated'
    agg = defaultdict(Counter)
    for r in rows:
        k = f"{r['model']}|{r['role']}"
        agg[k].update(menus=1, winner_flips=r['winner_flips'], plus_pass=r['pass_where_winner_fails'],
                      plus_fail=r['fail_where_winner_passes'], reversal=r['observed'])
    return rows, {k: dict(v) for k, v in agg.items()}


def speed_windows(fx):
    out = {}
    for t, f in fx.items():
        out[t] = {d: [window(f, d)[0], None if window(f, d)[1] == inf else window(f, d)[1]] for d in DEVICES}
        out[t]['legal_u'] = [f['legal'][0]/f['v0'], f['legal'][1]/f['v0']]
        out[t]['role'] = f['role']
    return out


def precision_sweep(cases, fx):
    res = {m: Counter() for m in MULTIPLIERS}
    coarsest = {}
    per_menu = defaultdict(dict)
    for c in cases:
        f = fx[c['task_id']]
        rank, W = weights(f, c['speeds'])
        for d in DEVICES:
            risk = np.array(c['arms'][d]['risk'])
            obj = risk+.045*np.arange(8)
            best = obj.min()
            ok_mults = []
            for m in MULTIPLIERS:
                try:
                    boxes = [box(f, s, d, m) for s in c['speeds']]
                except ValueError:
                    res[m]['infeasible'] += 1
                    continue
                n, bound = decide(W, boxes, .045)
                regret = obj[n-1]-best
                sgn = sign_box(*rng(W[-1]-W[0], boxes))
                res[m]['comparisons'] += 1
                res[m]['exact'] += bound <= TOL
                res[m]['near'] += bound <= .05+TOL
                res[m]['selected_optimal'] += abs(regret) < TOL
                res[m]['wrong_bound'] += regret > bound+TOL
                res[m]['sign_resolved'] += sgn is not None
                res[m]['wrong_sign'] += sgn is not None and sgn != c['arms'][d]['sign']
                res[m]['regret_sum'] += float(regret)
                if bound <= TOL:
                    ok_mults.append(m)
                per_menu[c['slot_id']][f'{d}|{m}'] = bool(bound <= TOL)
            # coarsest multiplier such that this and every finer multiplier certify exactly
            k = None
            for m in MULTIPLIERS:
                if m in ok_mults:
                    k = m
                else:
                    break
            coarsest[f"{c['slot_id']}|{d}"] = dict(model=c['model'], role=c['role'], coarsest=k)
    return {str(m): dict(v) for m, v in res.items()}, coarsest


def price_sweep(cases, fx):
    out = defaultdict(lambda: defaultdict(Counter))
    for c in cases:
        f = fx[c['task_id']]
        rank, W = weights(f, c['speeds'])
        for d in DEVICES:
            boxes = [o for o in c['arms'][d]['risk']]  # placeholder to keep structure
            risk = np.array(c['arms'][d]['risk'])
            cal = [box(f, s, d, 1) for s in c['speeds']]
            for lam in PRICES:
                obj = risk+lam*np.arange(8)
                opt = int(np.argmin(obj))+1
                n, bound = decide(W, cal, float(lam))
                k = f'{lam:.3f}'
                out[c['model']][k].update(comparisons=1, exact=bound <= TOL, optimal_budget_sum=opt,
                                          **{f'opt_{opt}': 1}, selected_optimal=abs(obj[n-1]-obj.min()) < TOL)
    return {m: {k: dict(v) for k, v in d.items()} for m, d in out.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fx = {f['id']: f for f in load(DESIGN/'fixtures.json')['fixtures']}
    cases = cohorts()
    rows, agg = support_decomposition(cases, fx)
    (OUT/'support_decomposition.json').write_text(json.dumps(dict(
        theorem='Full menu, uniform subsets: D_e = loss(winner) - mean loss. A strict reversal at deadband < 1/8 occurs iff the '
                'winner flips between receivers, the menu has a pass in the receiver where the winner fails, and a failure in '
                'the receiver where the winner passes.',
        menus=len(rows), theorem_agrees=sum(r['theorem_predicts'] == r['observed'] for r in rows),
        by_route_role=agg, rows=rows), indent=1, default=lambda o: o.item())+'\n', encoding='utf-8')
    (OUT/'speed_windows.json').write_text(json.dumps(speed_windows(fx), indent=1, default=lambda o: o.item())+'\n', encoding='utf-8')
    sweep, coarsest = precision_sweep(cases, fx)
    (OUT/'precision_sweep.json').write_text(json.dumps(dict(multipliers=MULTIPLIERS, base_steps=STEPS,
        sweep=sweep, coarsest=coarsest), indent=1, default=lambda o: o.item())+'\n', encoding='utf-8')
    (OUT/'price_sweep.json').write_text(json.dumps(dict(prices=PRICES, by_model=price_sweep(cases, fx)), default=lambda o: o.item())+'\n', encoding='utf-8')
    print('support theorem agreement', sum(r['theorem_predicts'] == r['observed'] for r in rows), '/', len(rows))
    for m in MULTIPLIERS:
        s = sweep[str(m)]
        print('x%-5s' % m, {k: s.get(k) for k in ('comparisons', 'exact', 'near', 'selected_optimal', 'wrong_bound', 'sign_resolved', 'wrong_sign', 'infeasible')})


if __name__ == '__main__':
    main()
