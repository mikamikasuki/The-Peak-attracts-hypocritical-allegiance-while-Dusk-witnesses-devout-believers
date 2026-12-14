"""Independent energy-window and exact finite-subset budget reference."""
from itertools import combinations
from math import isclose
PRICE = .045


def energy_window(scene, device):
    """Loss can change only at the seating work and at the first force-cap crossing."""
    g=scene['trigger']
    s=scene['seat']
    cap=scene['cap']
    if device=='hardening':
        stiffness=scene['hardness']
        seat_work=s*s/2 if s<=g else g*g/2+g*(s-g)+stiffness*(s-g)**2/2
        cap_work=cap*cap/2 if cap<=g else g*g/2+(cap*cap-g*g)/(2*stiffness)
    else:
        h=scene['width']
        p=scene['plateau']
        y=max(0., s-g)
        early=min(y,h)
        # Trapezoidal area through the initial collapse, with constant force afterward.
        force_at_early=g-(g-p)*early/h
        seat_work=s*s/2 if s<=g else g*g/2+early*(g+force_at_early)/2+max(y-h,0.)*p
        cap_work=cap*cap/2 if cap<g else float('inf')
    return seat_work,cap_work


def optimal_curve(order, labels):
    risk=[]
    for n in range(1,len(order)+1):
        samples=list(combinations(range(len(order)),n))
        risk.append(sum(labels[order[min(draw)]] for draw in samples)/len(samples))
    cost=[r+i*PRICE for i,r in enumerate(risk)]
    best=min(cost)
    return risk,cost,[k+1 for k,x in enumerate(cost) if abs(x-best)<=1e-9]
