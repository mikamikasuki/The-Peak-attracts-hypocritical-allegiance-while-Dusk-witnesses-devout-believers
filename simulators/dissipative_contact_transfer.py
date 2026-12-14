"""Time-domain reference for the dissipative loading experiment."""

from math import sqrt

from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

from dusk_audit.progressive_contact import CAP_FRACTION, DELTA, midpoint


def run(energy, mass, spring, gap, growth, location, strength, exponent, interval, return_trace):
    origin = {"elastic": float("inf"), "stage": gap, "distributed": 0.}[location]

    def reaction(x, velocity):
        active_travel = max(0., min(1., (x - origin) * 1000))
        elastic_load = spring * (max(0., x) + growth * max(0., x-gap))
        return elastic_load + strength * active_travel * (max(velocity, 0.) / .30)**exponent

    def rhs(_t, state):
        x, v, _ = state
        load = reaction(x, v)
        spring_load = spring * (max(0., x) + growth * max(0., x-gap))
        return v, -load/mass, (load-spring_load)*v

    def end(_t, state):
        return state[1]

    end.direction, end.terminal = -1, True
    t_error = 2e-9 if interval <= .000125 else 2e-7
    solution = solve_ivp(rhs, (0., .2), (0., sqrt(2*energy/mass), 0.), events=end, dense_output=True,
                         max_step=interval, atol=t_error/50, rtol=t_error)
    if len(solution.t_events[0]) != 1:
        raise RuntimeError("A first-rest event is required")
    x_max, _, dissipated = solution.y_events[0][0]
    x, v, work = solution.y
    forces = [reaction(float(a), float(b)) for a, b in zip(x, v, strict=True)]
    max_index = max(range(len(forces)), key=forces.__getitem__)
    if 0 < max_index < len(forces)-1:
        def objective(t):
            position, speed, _ = solution.sol(t)
            return -reaction(float(position), float(speed))

        candidate = minimize_scalar(objective, bounds=(solution.t[max_index-1], solution.t[max_index+1]),
                                    method="bounded", options={"xatol": 1e-12})
        peak = max(forces[max_index], -candidate.fun)
        peak_time = candidate.x if -candidate.fun > forces[max_index] else solution.t[max_index]
    else:
        peak, peak_time = forces[max_index], solution.t[max_index]
    stored = spring * (x_max**2 + growth * max(0., x_max-gap)**2) / 2
    result = {"peak": float(peak), "t_peak": float(peak_time), "stop": float(x_max), "arrival_energy": float(energy),
              "dissipated": float(dissipated), "energy_error": float(abs(stored+dissipated-energy)), "entry": bool(x_max > gap)}
    trace = [[float(a), float(b), float(c), float(d), float(e)] for a,b,c,d,e in
             zip(solution.t, x, v, work, forces, strict=True)] if return_trace else []
    return result, trace


def independently_computed_entry(speed, mass, brake, cap, active):
    if not active or speed <= cap:
        return mass * speed**2 / 2
    exit_speed = max(cap, sqrt(max(0., speed**2 - 2 * brake * DELTA / mass)))
    return mass * exit_speed**2 / 2


def replay(velocity, plant, active, ratio, location, strength, exponent, grid):
    cap = plant["target"] * CAP_FRACTION
    m = plant["mass"]
    entry = independently_computed_entry(velocity, m, plant["brake"], cap, active)
    return run(entry, m, plant["spring"], plant["gap"], (ratio-1)*plant["factor"],
               location, strength, exponent, grid, True)


def forecast_point(velocity, calibration, cap, active, ratio, location, strength, exponent):
    m, k, g, f, brake = [midpoint(calibration[key]) for key in ("mass", "spring", "gap", "stage_factor", "brake")]
    entry = independently_computed_entry(velocity, m, brake, cap, active)
    return run(entry, m, k, g, (ratio-1)*f, location, strength, exponent, .00025, False)[0]
