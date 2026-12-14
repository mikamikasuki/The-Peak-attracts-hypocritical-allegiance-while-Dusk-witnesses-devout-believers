"""Freeze, then reveal every draw of a predeclared physical fixture distribution."""
from hashlib import sha256
from itertools import product
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import math
from statistics import mean

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'processed_data/random_fixture_prospective'
SOURCE = ROOT / 'processed_data/cam_budget_transfer/forecast.json'
PROTOCOL = ROOT / 'preregistrations/random_fixture_prospective.md'
SEED, COUNT, STEP, EPS = 42714391, 96, .006, .04
MODES = tuple(product((0, 1), repeat=2))
FIBERS = tuple(tuple(tuple(i for i, mode in enumerate(MODES) if mode[q] == a)
                     for a in (0, 1)) for q in (0, 1))

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def write_new(path, payload):
    with path.open('x', encoding='utf8', newline='\n') as target:
        json.dump(payload, target, indent=2, allow_nan=False)
        target.write('\n')

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def stamp():
    return datetime.now(timezone.utc).isoformat()

def strength_box(value):
    reading = STEP * math.floor(value / STEP + .5)
    return reading - STEP/2, reading + STEP/2

def force(x, f, gain):
    ramp = min(1., max(0., (x-f['g'])/f['h']))
    shape = ramp*ramp*(3-2*ramp) if f['rounded'] else ramp
    return x+gain*shape

def work(x, f, gain, method):
    g, h = f['g'], f['h']
    if method == 'quadrature':
        knots = [k for k in (g, g+h) if 0 < k < x]
        return quad(force, 0., x, args=(f, gain), points=knots, epsabs=1e-11)[0]
    t = min(1., max(0., (x-g)/h))
    primitive = t**3-t**4/2 if f['rounded'] else t*t/2
    return x*x/2+gain*(h*primitive+max(0.,x-g-h))

def incident(speed, f, brake):
    if speed <= f['gate']:
        return speed**2/2
    return max(f['gate']**2/2, speed**2/2-brake)

def response_box(f, speed, mode, method):
    brake_on, cam_on = mode
    b0,b1 = strength_box(f['brake']) if brake_on else (0.,0.)
    g0,g1 = strength_box(f['gain']) if cam_on else (0.,0.)
    energies = (incident(speed,f,b1),incident(speed,f,b0))
    lows_highs = []
    for energy,gain in zip(energies, (g1,g0), strict=True):
        lows_highs.append(brentq(lambda x:work(x,f,gain,method)-energy,0.,math.sqrt(2*energy)+1e-6,
                                 xtol=1e-13))
    lo,hi=lows_highs
    scale=math.sqrt(f['mass']*f['spring'])*f['target']
    return [scale*force(lo,f,g0)-1e-7,scale*force(hi,f,g1)+1e-7]

def label(lo,hi):
    return 1 if lo>EPS else -1 if hi< -EPS else 0

def effect_boxes(f,method):
    r=[[response_box(f,v,mode,method) for v in f['speed_ratios']] for mode in MODES]
    out=[]
    for win in f['winners']:
        w=[.75 if i==win else -.25 for i in range(4)]
        boxes=[[0.,0.]]
        for arm in r[1:]:
            terms=[sorted((a*(lo-y),a*(hi-x))) for a,(lo,hi),(x,y) in zip(w,arm,r[0],strict=True)]
            boxes.append([sum(t[0] for t in terms),sum(t[1] for t in terms)])
        out.append(boxes)
    return out

def evaluate(boxes):
    calls=[];widths=[]
    for rank in boxes:
        by_probe=[];worst=[]
        for cells in FIBERS:
            column=[0]*4; widths_by_cell=[]
            for cell in cells:
                lo=min(rank[i][0] for i in cell)
                hi=max(rank[i][1] for i in cell)
                widths_by_cell.append(hi-lo)
                for mode in cell: column[mode]=label(lo,hi)
            by_probe.append(column);worst.append(max(widths_by_cell))
        calls.append(by_probe);widths.append(worst)
    counts=[[sum(v!=0 for v in c) for c in row] for row in calls]
    blind=max(range(2),key=lambda q:sum(c[q] for c in counts))
    choices={'fixed_brake':[0,0],'fixed_cam':[1,1],'blind':[blind,blind],
             'aware':[max(range(2),key=c.__getitem__) for c in counts],
             'width':[min(range(2),key=c.__getitem__) for c in widths]}
    return {name:[calls[i][q] for i,q in enumerate(pair)] for name,pair in choices.items()}

def definite_exchange(boxes):
    """Report an orientation only if all box completions have that orientation."""
    def labels(lo,hi):
        return ([1] if hi>EPS else [])+([-1] if lo < -EPS else [])+([0] if lo<=EPS and hi>=-EPS else [])
    allowed=[]
    for rank in boxes:
        choices=set()
        for signs in product(*(labels(*q) for q in rank)):
            on_brake=signs[2]==signs[3]!=0
            on_cam=signs[1]==signs[3]!=0
            choices.add((on_brake,on_cam))
        allowed.append(choices)
    if all(len(row)==1 for row in allowed):
        a,b=[next(iter(row)) for row in allowed]
        if a in ((True,False),(False,True)) and b==a[::-1]:
            return 1 if a[0] else -1
    return 0

def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=OUT/'forecast.json'
    if lock.exists() or (OUT/'reveal.json').exists():
        raise SystemExit('This fixed-seed experiment has already been frozen.')
    rows=read(SOURCE)['cases']
    rng=np.random.default_rng(SEED)
    cases=[]
    for j in range(COUNT):
        row=rows[int(rng.integers(len(rows)))]
        speed=row['menus']['natural']['speeds']
        target=row['scene']['target']
        f=dict(id=j+1,source=row['scene']['id'],speeds=speed,target=target,
               speed_ratios=[v/target for v in speed],
               winners=[min(range(4),key=lambda i:abs(speed[i]-target)),int(np.argmax(speed))],
               mass=float(rng.uniform(.16,.31)),spring=float(rng.uniform(590,1120)),
               gate=float(rng.uniform(.94,1.13)),brake=float(rng.uniform(.012,.16)),
               g=float(rng.uniform(.86,1.19)),h=float(rng.uniform(.045,.22)),
               gain=float(rng.uniform(.13,.95)),rounded=bool(rng.integers(2)))
        primary=effect_boxes(f,'primitive')
        control=effect_boxes(f,'quadrature')
        cases.append(dict(fixture=f,box=primary,exchange=definite_exchange(primary),
                          calls=evaluate(primary),quadrature_box=control,
                          quadrature_calls=evaluate(control)))
    write_new(lock,dict(frozen_utc=stamp(),seed=SEED,tolerance_N=EPS,count=COUNT,
              file_hashes={p.relative_to(ROOT).as_posix():digest(p) for p in (SOURCE,PROTOCOL,Path(__file__))},
              cases=cases))

def trajectory(f,mode,speed,method):
    brake_on,cam_on=mode
    # Dimensionless distance and time. The gate releases the constant brake at its speed cap.
    v=speed
    if brake_on and v>f['gate']:
        def release(_,y): return y[1]-f['gate']
        def contact(_,y): return y[0]-1.
        release.terminal=contact.terminal=True
        release.direction=-1
        contact.direction=1
        brake=solve_ivp(lambda _,y:(y[1],-f['brake']),(0.,2.),(0.,v),
                        events=(release,contact),method=method,atol=1e-11,rtol=1e-10)
        v=brake.y[1,-1]
    gain=f['gain'] if cam_on else 0.
    def rest(_,y):return y[1]
    rest.direction=-1
    rest.terminal=True
    run=solve_ivp(lambda _,y:(y[1],-force(y[0],f,gain)),(0.,3.),(0.,v),
                  method=method,events=rest,atol=1e-11,rtol=1e-10,max_step=.08)
    if len(run.t_events[0])!=1:raise RuntimeError('No first-rest event')
    depth=float(run.y_events[0][0,0])
    return float(force(depth,f,gain)*math.sqrt(f['mass']*f['spring'])*f['target']),depth

def reveal():
    lock=OUT/'forecast.json'; seal=read(lock)
    for key,expected in seal['file_hashes'].items():
        assert digest(ROOT/key)==expected,key
    records=[]
    for c in seal['cases']:
        f=c['fixture']; outcomes=[]
        error=0.
        for mode in MODES:
            arms=[]
            for speed in f['speed_ratios']:
                a=trajectory(f,mode,speed,'DOP853')
                b=trajectory(f,mode,speed,'RK45')
                error=max(error,abs(a[0]-b[0]))
                arms.append(dict(peak=a[0],depth=a[1],peak_check=b[0],depth_check=b[1]))
            outcomes.append(arms)
        def contrasts(field):
            peaks=[[a[field] for a in row] for row in outcomes]
            out=[]
            for i in f['winners']:
                d=[r[i]-mean(r) for r in peaks]
                out.append([v-d[0] for v in d])
            return out
        d=contrasts('peak'); second=contrasts('peak_check')
        assert [[label(v,v) for v in row] for row in d]==[[label(v,v) for v in row] for row in second]
        exact=[[[x,x] for x in row] for row in d]
        records.append(dict(id=f['id'],outcomes=outcomes,actual=d,
                            exchange=definite_exchange(exact),oracle=evaluate(exact),force_solver_error_N=error))
    write_new(OUT/'reveal.json',dict(forecast_sha256=digest(lock),revealed_utc=stamp(),cases=records))

def score():
    lock=OUT/'forecast.json'; predictions=read(lock)
    reveal_path=OUT/'reveal.json'
    outcomes=read(reveal_path)
    assert outcomes['forecast_sha256']==digest(lock)
    counts={}
    saved=[]
    for f,r in zip(predictions['cases'],outcomes['cases'],strict=True):
        assert f['fixture']['id']==r['id']
        truth=np.sign(r['actual'])*(np.abs(r['actual'])>EPS)
        calls={**f['calls'],'quadrature':f['quadrature_calls']['aware'],
               'oracle_blind':r['oracle']['blind'],'oracle_aware':r['oracle']['aware']}
        per={}
        for key,v in calls.items():
            v=np.array(v); hit=int(np.sum((v!=0)&(v==truth)));wrong=int(np.sum((v!=0)&(v!=truth)))
            per[key]=[hit,wrong]
            counts.setdefault(key,[]).append([hit,wrong])
        cover=[[lo<=x<=hi for (lo,hi),x in zip(box,actual,strict=True)]
               for box,actual in zip(f['box'],r['actual'],strict=True)]
        saved.append(dict(id=r['id'],rounded=f['fixture']['rounded'],actual=r['actual'],
                          box=f['box'],calls=per,predicted_exchange=f['exchange'],
                          actual_exchange=r['exchange'],coverage=int(np.sum(cover))))
    delta=np.array(counts['aware'])[:,0]-np.array(counts['blind'])[:,0]
    ix=np.random.default_rng(1221).integers(0,COUNT,size=(10000,COUNT))
    interval=list(map(float,np.percentile(delta[ix].sum(axis=1),[2.5,97.5])))
    summary=dict(total_cases=COUNT*8,rollouts=COUNT*16,policies={k:np.array(v).sum(0).tolist() for k,v in counts.items()},
                 coverage=sum(r['coverage'] for r in saved),additional=int(delta.sum()),interval_fixture_bootstrap=interval,
                 primary_pass=interval[0]>0 and sum(v[1] for v in counts['aware'])==0,
                 secondary_pass=int(delta.sum())>=16,
                 predicted=sum(r['predicted_exchange']!=0 for r in saved),
                 observed=sum(r['actual_exchange']!=0 for r in saved),
                 predicted_correctly=sum(r['predicted_exchange']==r['actual_exchange']!=0 for r in saved),
                 force_solver_max=max(r['force_solver_error_N'] for r in outcomes['cases']))
    write_new(OUT/'score.json',dict(forecast_sha256=digest(lock),reveal_sha256=digest(reveal_path),summary=summary,cases=saved))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('freeze','reveal','score'))
    parser.add_argument('--output', type=Path, required=True, help='Directory for the new freeze, reveal and score')
    args = parser.parse_args()
    OUT = args.output.resolve()
    globals()[args.stage]()
