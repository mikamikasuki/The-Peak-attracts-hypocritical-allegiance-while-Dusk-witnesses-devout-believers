"""Theory checks and window-coupled JiGE on the sealed two-provider confirmation.

Outputs processed_data/jige_analysis/theory_checks.json. No model calls, no new dynamics.
  1. closed form of the zero-price optimum (n* = t+1 when the top command passes)
  2. monotone-sign law for all 28 budget pairs
  3. flip as a task property
  4. nested (floor-anchored dyadic) reading cells: box JiGE and window-coupled JiGE, per-decision monotonicity
  5. lambda -> 0+ certification: predicted versus observed dip
"""
import json
from collections import Counter, defaultdict
from math import inf, sqrt, floor
import numpy as np
import analysis.jige_deep_analysis as jd

OUT = jd.OUT
EPS, TOL = .10, 1e-9
WIDTHS = (0.25, 0.5, 1, 2, 4, 8, 16, 32)
STEPS = jd.STEPS
LAM = .045
LAMS = (0.0, 0.01, 0.045)


def nested(x, step):
    k = floor(x/step)
    return k*step, (k+1)*step


def cell(f, dev, mult):
    gl, gh = nested(f['trigger'], STEPS['trigger']*mult)
    key = 'hardness' if dev == 'hardening' else 'plateau'
    vl, vh = nested(f[key], STEPS[key]*mult)
    gl = max(gl, 1e-6)
    if dev == 'crush':
        vl = max(vl, 1e-6); vh = min(vh, gl-1e-9)  # a crushing plateau lies below the trigger force (structural)
    return (gl, gh), (vl, vh)


def window_at(f, dev, g, v):
    lo = sqrt(2*jd.work(f['seat'], g, v, f['width'], dev))
    cap = f['cap']
    if dev == 'hardening':
        hi = cap if cap <= g else sqrt(g*g+(cap*cap-g*g)/v)
    else:
        hi = cap if cap < g else inf
    return lo, hi


def window_ranges(f, dev, mult, n=21):
    (gl, gh), (vl, vh) = cell(f, dev, mult)
    los, his, corner_lo, corner_hi = [], [], [], []
    for i, g in enumerate(np.linspace(gl, gh, n)):
        for j, v in enumerate(np.linspace(vl, vh, n)):
            lo, hi = window_at(f, dev, g, v)
            los.append(lo); his.append(hi)
            if i in (0, n-1) and j in (0, n-1):
                corner_lo.append(lo); corner_hi.append(hi)
    corner_ok = (min(los) == min(corner_lo) and max(los) == max(corner_lo) and min(his) == min(corner_hi) and max(his) == max(corner_hi))
    return (min(los), max(los)), (min(his), max(his)), corner_ok


def patterns(u, lo_rng, hi_rng):
    los = {lo_rng[0], lo_rng[1]} | {x for x in u if lo_rng[0] <= x <= lo_rng[1]} | {x+1e-12 for x in u if lo_rng[0] <= x+1e-12 <= lo_rng[1]}
    his = {hi_rng[0], hi_rng[1]} | {x for x in u if hi_rng[0] <= x <= hi_rng[1]} | {x-1e-12 for x in u if hi_rng[0] <= x-1e-12 <= hi_rng[1]}
    pats = {tuple(int(not (lo <= x <= hi)) for x in u) for lo in los for hi in his}
    return np.array(sorted(pats), dtype=float)


def decide_patterns(W, P, lam):
    reg = []
    for i, w in enumerate(W):
        reg.append(max(float(np.max(P@(w-v)))+lam*(i-j) for j, v in enumerate(W)))
    n = min(range(len(W)), key=lambda i: (round(reg[i], 12), i))
    return n+1, reg[n]


def box_nested(f, speed, dev, mult):
    old = jd.band
    jd.band = lambda x, step: nested(x, step)
    try:
        return jd.box(f, speed, dev, mult)
    finally:
        jd.band = old


def main():
    fx = {f['id']: f for f in jd.load(jd.DESIGN/'fixtures.json')['fixtures']}
    cases = jd.cohorts()
    res = dict(closed_form=Counter(), monotone=Counter(), flip={}, sweep={}, dip={}, window_consistency=Counter(), corner=Counter())
    per = defaultdict(dict)
    # task-level flip property
    flips = defaultdict(list)
    for c in cases:
        L = {d: [o['primary']['loss'] for o in c['outcomes'][d]] for d in jd.DEVICES}
        flips[c['task_id']].append(L['hardening'][c['rank'][0]] != L['crush'][c['rank'][0]])
    maj = {t: Counter(v).most_common(1)[0][0] for t, v in flips.items()}
    res['flip'] = dict(menus=sum(len(v) for v in flips.values()), agree_with_task_majority=sum(sum(x == maj[t] for x in v) for t, v in flips.items()),
                       unanimous_tasks=sum(len(set(v)) == 1 for v in flips.values()), tasks=len(flips))
    sweep = {k: {m: Counter() for m in WIDTHS} for k in ('box', 'window')}
    for c in cases:
        f = fx[c['task_id']]; M = len(c['speeds'])
        rank, W = jd.weights(f, c['speeds'])
        pos = {i: M-k for k, i in enumerate(rank)}  # 1 = lowest rank, M = top
        u = [s/f['v0'] for s in c['speeds']]
        Ls = {}
        for d in jd.DEVICES:
            ell = np.array([o['primary']['loss'] for o in c['outcomes'][d]], float); Ls[d] = ell
            risk = W@ell
            assert np.allclose(risk, c['arms'][d]['risk'], atol=1e-9)
            lo, hi = window_at(f, d, f['trigger'], f['hardness'] if d == 'hardening' else f['plateau'])
            res['window_consistency'][bool(all(int(not (lo <= x <= hi)) == e for x, e in zip(u, ell)))] += 1
            # 1. closed form at lambda = 0
            if ell[rank[0]] == 0:
                t = max([pos[i] for i in range(M) if ell[i] == 1], default=0)
                nstar = int(np.argmin(np.round(risk, 12)))+1
                res['closed_form'][nstar == t+1] += 1
            # 2. monotone-sign law for each budget pair
        for m in range(M):
            for n in range(m+1, M):
                w = W[n]-W[m]
                D = {d: float(w@Ls[d]) for d in jd.DEVICES}
                def nonincreasing(e):  # failures only on lower ranks: no failure above a pass
                    return all(not (e[i] == 1 and e[j] == 0 and pos[i] > pos[j]) for i in range(M) for j in range(M))
                def nondecreasing(e):
                    return all(not (e[i] == 0 and e[j] == 1 and pos[i] > pos[j]) for i in range(M) for j in range(M))
                for d in jd.DEVICES:
                    if nonincreasing(Ls[d]): assert D[d] <= TOL
                    if nondecreasing(Ls[d]): assert D[d] >= -TOL
                rev = (D['hardening'] > EPS and D['crush'] < -EPS) or (D['hardening'] < -EPS and D['crush'] > EPS)
                res['monotone']['contrasts'] += 1; res['monotone']['reversals'] += rev
                if rev:
                    up, dn = ('hardening', 'crush') if D['hardening'] > 0 else ('crush', 'hardening')
                    res['monotone']['reversal_with_required_nonmonotone'] += (not nonincreasing(Ls[up])) and (not nondecreasing(Ls[dn]))
        # 4. nested sweeps
        for d in jd.DEVICES:
            ell = Ls[d]; risk = W@ell
            for m in WIDTHS:
                lr, hr, ok = window_ranges(f, d, m)
                res['corner'][ok] += 1
                P = patterns(u, lr, hr)
                truth = tuple(int(x) for x in ell)
                assert truth in {tuple(int(x) for x in p) for p in P}, 'true pattern outside window set'
                boxes = [box_nested(f, s, d, m) for s in c['speeds']]
                for lam in LAMS:
                    obj = risk+lam*np.arange(M)
                    nw, bw = decide_patterns(W, P, lam)
                    nb, bb = jd.decide(W, boxes, lam)
                    for kind, n_, b_ in (('box', nb, bb), ('window', nw, bw)):
                        key = f'{lam}'
                        s = sweep[kind][m]
                        s[key+'|exact'] += b_ <= TOL
                        s[key+'|wrong'] += obj[n_-1]-obj.min() > b_+TOL
                        s[key+'|selected_optimal'] += abs(obj[n_-1]-obj.min()) < TOL
                        per[f"{c['slot_id']}|{d}|{lam}"][f'{kind}|{m}'] = bool(b_ <= TOL)
                    # general zero-price law, per decision (binary patterns)
                    if lam in (0.0, 0.01):
                        rk = np.round(P@W.T, 12)  # pattern x budget risk
                        amin = [set(np.flatnonzero(row == row.min())) for row in rk]
                        if lam == 0.0:
                            pred = bool(set.intersection(*amin))
                        else:
                            pred = len({min(a_) for a_ in amin}) == 1
                        assert pred == (bw <= TOL), ('zero-price law', c['slot_id'], d, m, lam)
                        res['dip'].setdefault('general', Counter())[f'{lam}|{m}'] += pred
                    # lambda -> 0+ characterisation, window-coupled
                    if lam == 0.01:
                        sure_top = all(p[rank[0]] == 0 for p in P)
                        tset = {max([pos[i] for i in range(M) if p[i] == 1], default=0) for p in P}
                        key = f'window|{m}'
                        res['dip'].setdefault(key, Counter())
                        res['dip'][key]['top_sure_pass'] += sure_top
                        res['dip'][key]['top_sure_pass_and_t_pinned'] += sure_top and len(tset) == 1
                        res['dip'][key]['certified_0.01_given_top_sure'] += sure_top and bw <= TOL
                        assert (sure_top and bw <= TOL) == (sure_top and len(tset) == 1), 'depth law (c) per decision'
    # per-decision monotonicity in width (nested cells)
    mono = Counter()
    for k, v in per.items():
        for kind in ('box', 'window'):
            seq = [v[f'{kind}|{m}'] for m in WIDTHS]
            mono[kind] += all(seq[i] >= seq[i+1] for i in range(len(seq)-1))
    res['per_decision_monotone'] = dict(mono, decisions=len(per))
    res['sweep'] = {k: {str(m): dict(v) for m, v in d.items()} for k, d in sweep.items()}
    res['closed_form'] = dict(res['closed_form']); res['monotone'] = dict(res['monotone'])
    res['window_consistency'] = dict(res['window_consistency']); res['corner'] = dict(res['corner'])
    res['dip'] = {k: dict(v) for k, v in res['dip'].items()}
    # coarsest sufficient nested width per decision at the sealed price (window-coupled and box)
    kappa = defaultdict(Counter)
    for k, v in per.items():
        if not k.endswith(f'|{LAM}'): continue
        for kind in ('box', 'window'):
            best = None
            for m in WIDTHS:
                if v[f'{kind}|{m}']: best = m
                else: break
            kappa[kind][str(best)] += 1
    res['coarsest_sufficient'] = {k: dict(v) for k, v in kappa.items()}
    (OUT/'theory_checks.json').write_text(json.dumps(res, indent=1, default=lambda o: o.item())+'\n', encoding='utf-8')
    print(json.dumps({k: res[k] for k in ('closed_form', 'monotone', 'flip', 'window_consistency', 'corner', 'per_decision_monotone', 'coarsest_sufficient')}, default=lambda o: o.item()))
    for kind in ('box', 'window'):
        for m in WIDTHS:
            s = res['sweep'][kind][str(m)]
            print(kind, m, {k: s.get(k) for k in sorted(s)})
    print(res['dip'])


if __name__ == '__main__':
    main()
