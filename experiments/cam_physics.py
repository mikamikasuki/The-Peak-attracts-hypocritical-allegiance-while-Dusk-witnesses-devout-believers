"""Contact force, work, response enclosures and rollout for the held-out cam."""
from itertools import product
from functools import partial
from math import fsum, sqrt
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from dusk_audit.progressive_contact import bounds, expected_weights, subtract
from experiments.spring_physics import quantize
GAINS = (.4, .8, 1.2)
STEPS = (.00010, .00005)
METHODS = ("phase_work", "numerical_work")
MODES = tuple(product(range(2), GAINS))
MENU_NAMES = ("natural", "rule")
CALIBRATION, FORCE_PADDING, DEPTH_PADDING, DEADBAND = .003, .006, .000010, .02


def cam_force(x, onset, travel, gain):
    t = min(1., max(0., (x - onset) / travel))
    return x + gain * t**2 * (3 - 2*t)


def cam_work(x, onset, travel, gain):
    t = min(1., max(0., (x - onset) / travel))
    return x*x/2 + gain * (travel * (t**3 - t**4/2) + max(0., x-onset-travel))


def response_box(scene, speed, mode, method):
    onset_index, gain = mode
    onset = scene["onsets"][onset_index]
    travel = scene["travel"]
    force = partial(cam_force, onset=onset, travel=travel, gain=gain)
    if method == "phase_work":
        work = partial(cam_work, onset=onset, travel=travel, gain=gain)
    else:
        def work(x):
            knots = [k for k in (onset, onset + travel) if 0 < k < x]
            return quad(force, 0., x, points=knots, epsabs=2e-12, epsrel=2e-12)[0]

    nominal_energy = (speed / scene["target"])**2 / 2
    ratio = (1 + CALIBRATION) / (1 - CALIBRATION)
    energy = (nominal_energy / ratio, nominal_energy * ratio)
    low, high = [brentq(lambda x: work(x)-e, 0., sqrt(2*e)+.001, xtol=1e-13) for e in energy]
    depth = (low * scene["scale_x"] - DEPTH_PADDING, high * scene["scale_x"] + DEPTH_PADDING)
    force_scale = scene["spring"] * scene["scale_x"]
    peak = (force(low) * force_scale * (1-CALIBRATION) - FORCE_PADDING,
            force(high) * force_scale * (1+CALIBRATION) + FORCE_PADDING)
    robust = depth[0] >= scene["seat"] and peak[1] <= scene["limit"]
    possible = depth[1] >= scene["seat"] and peak[0] <= scene["limit"]
    return {"peak": peak, "depth": depth, "success": (int(robust), int(possible))}


def force_reading(scene, mode, site, scale):
    index, gain = mode
    u = scene["measure_at"][site]
    return scale * scene["scale_x"] * cam_force(u, scene["onsets"][index], scene["travel"], gain)


def compatible(scene, measurements):
    return [mode for mode in MODES if all(
        force_reading(scene, mode, site, scene["spring"] * (1-CALIBRATION)) <= reading+.05000001
        and force_reading(scene, mode, site, scene["spring"] * (1+CALIBRATION)) >= reading-.05000001
        for site, reading in measurements)]


def hull(intervals):
    return min(x[0] for x in intervals), max(x[1] for x in intervals)


def direction(interval):
    low, high = interval
    if low > DEADBAND:
        return 1
    if high < -DEADBAND:
        return -1
    if low >= -DEADBAND and high <= DEADBAND:
        return 0
    return None


def summarize_information(weights, predictions):
    signed = subtract(weights[0], weights[-1])
    contrast = hull([bounds(signed, [x["peak"] for x in devices]) for devices in predictions])
    contract = [hull([bounds(w, [x["success"] for x in devices]) for devices in predictions]) for w in weights]
    feasible = [i for i, x in enumerate(contract) if x[0] >= 1-1e-12]
    budget = min(feasible) if feasible else None
    possible = any(x[1] >= 1-1e-12 for x in contract)
    exact = (not possible) if budget is None else all(x[1] < 1-1e-12 for x in contract[:budget])
    return {"contrast": contrast, "direction": direction(contrast), "contract": contract,
            "selected": None if budget is None else budget+1, "optimal_identified": exact}


def categorical_reading_paths(scene, private, mode):
    truth = [quantize(force_reading(scene, mode, site, private["spring"]), .1) for site in range(2)]
    paths = {"none": [], "onset": [(0, truth[0])], "plateau": [(1, truth[1])],
             "both": [(0, truth[0]), (1, truth[1])]}
    choices = {path: compatible(scene, measurements) for path, measurements in paths.items()}
    if any(mode not in c for c in choices.values()):
        raise ValueError("The simulated instrument excluded its own calibrated device")
    return truth, choices


def menu_for(scene, natural):
    lower, upper = min(natural), max(natural)
    rule = [lower, (2*lower+upper)/3, (lower+2*upper)/3, upper]
    menus = {}
    for name, speeds in zip(MENU_NAMES, (natural, rule), strict=True):
        rank = sorted(range(4), key=lambda i: (round(abs(speeds[i]-scene["target"]), 12), i))
        menus[name] = {"speeds": speeds, "rank": rank, "weights": expected_weights(rank)}
    return menus


def integrate(scene, private, menus, dt):
    speed = np.asarray([menus[name]["speeds"] for name in MENU_NAMES])
    speed = np.tile(speed.ravel(), len(MODES))
    onset = np.repeat([scene["onsets"][i] for i, _ in MODES], 8)
    gain = np.repeat([a for _, a in MODES], 8)
    unit = scene["scale_x"]
    spring = private["spring"]

    def force(x):
        z = np.clip((x/unit - onset) / scene["travel"], 0, 1)
        return spring * (x + gain*unit*z*z*(3-2*z))

    x = np.zeros_like(speed)
    v = speed.copy()
    stopped = np.zeros_like(speed, dtype=bool)
    stop = x.copy()
    stop_step = np.zeros_like(speed, dtype=int)
    trajectory = [(x.copy(), v.copy())]
    for tick in range(1, 2001):
        halfway = v - dt/2 * force(x) / private["mass"]
        new_x = x + dt*halfway
        new_v = halfway - dt/2 * force(new_x) / private["mass"]
        ending = (new_v <= 0) & ~stopped
        fraction = np.divide(v, v-new_v, out=np.zeros_like(v), where=ending)
        stop[ending] = (x + (new_x-x)*fraction)[ending]
        stop_step[ending] = tick
        stopped |= ending
        x = np.where(stopped, stop, new_x)
        v = np.where(stopped, 0., new_v)
        trajectory.append((x.copy(), v.copy()))
        if stopped.all():
            break
    if not stopped.all():
        raise ValueError("An impact reached the time cap without a first rest")
    return stop, force(stop), stop_step, np.asarray(trajectory)


def deployment(weights, peak, ok):
    risks = [fsum(w*x for w,x in zip(row,peak,strict=True)) for row in weights]
    successes = [fsum(w*x for w,x in zip(row,ok,strict=True)) for row in weights]
    minimum = next((i+1 for i,s in enumerate(successes) if s >= 1-1e-12), None)
    return {"peak_curve": risks, "success_curve": successes, "minimum": minimum,
            "contrast": risks[-1]-risks[0], "direction": direction((risks[-1]-risks[0],)*2)}
