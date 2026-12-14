"""Energy-domain predictions for a staged, conservative elastic contact."""

from itertools import combinations
from math import fsum, sqrt


DELTA = 0.025
ACTIVATION = (1, 3, 7, 13, 25)
CAP_FRACTION = 1.03


def expected_weights(rank):
    menu = len(rank)
    weights = []
    for budget in range(1, menu + 1):
        points = list(combinations(range(menu), budget))
        weights.append([sum(min(set(draw), key=rank.index) == j for draw in points) / len(points) for j in range(menu)])
    return weights


def arrival_energy(speed, mass, brake, cap, active):
    energy = mass * speed**2 / 2
    if not active or speed <= cap:
        return energy
    return max(mass * cap**2 / 2, energy - DELTA * brake)


def load(energy, spring, gap, ratio):
    engaged = max(0., energy - spring * gap**2 / 2)
    return sqrt(2 * spring * (energy + (ratio - 1) * engaged))


def work_peak(energy, spring, gap, ratio):
    def work(x):
        return (spring * x * x + spring * (ratio - 1) * max(0., x - gap)**2) / 2

    lower, upper = 0., sqrt(2 * energy / spring)
    for _ in range(48):
        middle = (lower + upper) / 2
        if work(middle) < energy:
            lower = middle
        else:
            upper = middle
    x = (lower + upper) / 2
    return spring * (x + (ratio - 1) * max(0., x - gap))


def peak_box(speed, physical, cap, active, ratio, gap_known=True):
    ml, mh = physical["mass"]
    kl, kh = physical["spring"]
    gl, gh = physical["gap"] if gap_known else physical["spacer_design_range"]
    bl, bh = physical["brake"]
    fl, fh = physical["stage_factor"]
    rl, rh = 1 + (ratio - 1) * fl, 1 + (ratio - 1) * fh
    el = arrival_energy(speed, ml, bh, cap, active)
    eh = arrival_energy(speed, mh, bl, cap, active)
    engaged_lo = max(0., el - kh * gh**2 / 2)
    engaged_hi = max(0., eh - kl * gl**2 / 2)
    return sqrt(2 * kl * (el + (rl - 1) * engaged_lo)), sqrt(2 * kh * (eh + (rh - 1) * engaged_hi))


def subtract(first, last):
    return [b - a for a, b in zip(first, last, strict=True)]


def bounds(weights, boxes):
    low, high = zip(*(sorted((w * a, w * b)) for w, (a, b) in zip(weights, boxes, strict=True)), strict=True)
    return fsum(low), fsum(high)


def midpoint(limits):
    return fsum(limits) / 2


def root(function, lower=1., upper=25.):
    if function(lower) <= 0 or function(upper) >= 0:
        return None
    for _ in range(45):
        middle = (lower + upper) / 2
        if function(middle) > 0:
            lower = middle
        else:
            upper = middle
    return (lower + upper) / 2
