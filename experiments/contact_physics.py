"""Force laws, equal-information prediction and independent impact rollout."""
from math import fsum, sqrt, inf, floor, comb
from itertools import combinations
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
COST, EPS, REGRET_TOLERANCE, TOL = .045, .10, .05, 1e-9
DEVICES = ("hardening", "crush")
METHODS = ("calibrated", "quadrature", "linear")


def force_curve(x, g, value, h, device):
    if x <= g:
        return x
    if device == 'hardening':
        return g+value*(x-g)
    mix = min((x-g)/h, 1.)
    return g*(1-mix)+value*mix


def work_curve(x, g, value, h, device):
    y = max(0.,x-g)
    if not y:
        return x*x/2
    if device == 'hardening':
        return g*g/2+g*y+value*y*y/2
    travel = min(y,h)
    work = g*g/2+g*travel+(value-g)*travel*travel/(2*h)
    return work+max(y-h,0.)*value


def reading_band(x,step):
    center = round(x/step)*step
    return center-step/2,center+step/2


def contract_box(scene, speed, device, method):
    u = speed / scene['v0']
    if method == 'linear':
        miss = int(not (scene['seat']<=u<=scene['cap']))
        return dict(depth=[u,u], peak=[u,u], loss=[miss,miss])
    trigger_low,trigger_high=reading_band(scene['trigger'],.006)
    h=scene['width']
    if device == 'hardening':
        value_low,value_high=reading_band(scene['hardness'],.02)
        least=(trigger_high,value_low)
        most=(trigger_low,value_high)
    else:
        value_low,value_high=reading_band(scene['plateau'],.010)
        assert 0 < value_low <= value_high < trigger_low
        least=(trigger_low,value_low)
        most=(trigger_high,value_high)
    energy=u*u/2
    def rest(parameters):
        g,v=parameters
        if method == 'calibrated':
            def work(x):
                return work_curve(x,g,v,h,device)
        else:
            def work(x):
                knots=[c for c in (g,g+h) if 0<c<x]
                return quad(force_curve,0.,x,args=(g,v,h,device),points=knots,epsabs=1e-12)[0]
        return brentq(lambda x:work(x)-energy,0.,4.,xtol=1e-13)
    depth=[rest(most)-TOL,rest(least)+TOL]
    if device=='hardening':
        peak=[force_curve(depth[0],*least,h,device)-TOL,force_curve(depth[1],*most,h,device)+TOL]
    else:
        peak=[min(depth[0],trigger_low)-TOL,min(depth[1],trigger_high)+TOL]
    certainly_pass=depth[0]>=scene['seat'] and peak[1]<=scene['cap']
    can_pass=depth[1]>=scene['seat'] and peak[0]<=scene['cap']
    return dict(depth=depth,peak=peak,loss=[int(not can_pass),int(not certainly_pass)])


def selected_weights(scene,speeds):
    rank=sorted(range(len(speeds)),key=lambda i:(round(abs(speeds[i]-scene['v0']),12),i))
    counts=[]
    for size in range(1,len(speeds)+1):
        subsets=list(combinations(rank,size))
        counts.append([sum(q[0]==i for q in subsets)/len(subsets) for i in range(len(speeds))])
    return rank,np.array(counts)


def range_of(weights, boxes):
    bounds=[sorted((w*lo,w*hi)) for w,(lo,hi) in zip(weights,boxes,strict=True)]
    return [fsum(row[0] for row in bounds),fsum(row[1] for row in bounds)]


def sign_box(lo,hi):
    if lo>EPS+TOL:
        return 1
    if hi< -EPS-TOL:
        return -1
    if lo>=-EPS-TOL and hi<=EPS+TOL:
        return 0
    return None


def predict(weights, boxes):
    contrast=range_of(weights[-1]-weights[0],boxes)
    curve=[range_of(w,boxes) for w in weights]
    regrets=[]
    for i,w in enumerate(weights):
        rivals=[range_of(w-v,boxes)[1]+COST*(i-j) for j,v in enumerate(weights)]
        regrets.append(max(rivals))
    selected=min(range(len(weights)),key=lambda i:(round(regrets[i],12),i))
    return dict(contrast=contrast,sign=sign_box(*contrast),risk=curve,budget=selected+1,
                regret_bound=regrets[selected],budget_bounds=regrets,
                exact_certificate=regrets[selected]<=TOL,
                regret_certificate=regrets[selected]<=REGRET_TOLERANCE+TOL)


def reversal(first,second):
    if first==0 or second==0:
        return False
    if first is None or second is None:
        return None
    return first!=second


def rollout(scene, speed, device, solver):
    """Integrate the force in three loading phases and locate first rest by event."""
    g=scene['trigger']; h=scene['width']
    def dynamics(_,y):
        x,v=y
        if x < g:
            force=x
        elif device=='hardening':
            force=x+(scene['hardness']-1.)*(x-g)
        else:
            remaining=max(0.,1.-(x-g)/h)
            force=scene['plateau']+(g-scene['plateau'])*remaining
        return v,-force
    def rest(_,y):
        return y[1]
    rest.terminal=True
    rest.direction=-1
    def engagement(_,y):
        return y[0]-g
    engagement.direction=1
    init=(0.,speed/scene['v0'])
    sol=solve_ivp(dynamics,(0.,6.),init,method=solver,events=(rest,engagement),
                  rtol=1e-10,atol=1e-11,max_step=.035)
    if len(sol.t_events[0])!=1:
        raise RuntimeError('A first-rest event is required for each admissible command.')
    depth=float(sol.y_events[0][0,0])
    reached=bool(len(sol.t_events[1]))
    if device=='crush' and reached:
        peak=g
    else:
        peak=-dynamics(0.,(depth,0.))[1]
    miss=int(not (depth>=scene['seat'] and peak<=scene['cap']))
    return dict(depth=depth,peak=peak,engaged=reached,loss=miss,
                rest_time_s=float(sol.t_events[0][0])*sqrt(scene['mass']/scene['stiffness']))
