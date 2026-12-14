"""Which static reading does each decision need? Window-coupled JiGE on nested cells, widening one reading at a time to 32x.
Output: processed_data/jige_analysis/binding_reading.json (archived sealed menus; no new rollouts)."""
import json
from collections import Counter, defaultdict
import numpy as np
import analysis.jige_deep_analysis as jd
import analysis.jige_theory_checks as tc
BROAD = {'gpt-6-luna', 'claude-haiku-5-5'}; TOL = 1e-9; WIDE = 32

def cell2(f, dev, mg, mv):
    gl, gh = tc.nested(f['trigger'], tc.STEPS['trigger']*mg)
    key = 'hardness' if dev == 'hardening' else 'plateau'
    vl, vh = tc.nested(f[key], tc.STEPS[key]*mv)
    gl = max(gl, 1e-6)
    if dev == 'crush':
        vl = max(vl, 1e-6); vh = min(vh, gl-1e-9)
    return (gl, gh), (vl, vh)

def certified(f, dev, u, W, lam, mg, mv):
    old = tc.cell
    tc.cell = lambda f_, d_, m_: cell2(f_, d_, mg, mv)
    try:
        lr, hr, _ = tc.window_ranges(f, dev, 1)
    finally:
        tc.cell = old
    P = tc.patterns(u, lr, hr)
    return tc.decide_patterns(W, P, lam)[1] <= TOL

def main():
    fx = {f['id']: f for f in jd.load(jd.DESIGN/'fixtures.json')['fixtures']}
    out = {}
    for lam in (0.045, 0.01):
        tab = defaultdict(Counter)
        for c in jd.cohorts():
            f = fx[c['task_id']]; _, W = jd.weights(f, c['speeds']); u = [s/f['v0'] for s in c['speeds']]
            grp = 'broad' if c['model'] in BROAD else 'narrow'
            for d in jd.DEVICES:
                base = certified(f, d, u, W, lam, 1, 1)
                if not base:
                    cls = 'not certified at 1x'
                else:
                    tg = certified(f, d, u, W, lam, WIDE, 1); sv = certified(f, d, u, W, lam, 1, WIDE)
                    cls = {(True, True): 'neither binding', (False, True): 'trigger binding', (True, False): 'second-stage binding', (False, False): 'both binding'}[(tg, sv)]
                for k in (grp, f'{grp}|{d}', 'all', f'all|{d}', c['model']): tab[k][cls] += 1
        out[str(lam)] = {k: dict(v) for k, v in tab.items()}
    (jd.OUT/'binding_reading.json').write_text(json.dumps(out, indent=1)+'\n', encoding='utf-8')
    for lam, t in out.items():
        print(lam)
        for k in ('all', 'broad', 'narrow', 'broad|hardening', 'narrow|hardening', 'broad|crush', 'narrow|crush'):
            print(' ', k, t[k])

if __name__ == '__main__':
    main()
