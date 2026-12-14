"""Displacement-domain force certificates for uncertain loading resistance."""

from math import log, sqrt

from dusk_audit.progressive_contact import arrival_energy


REFERENCE = .30
EXPONENTS = (.75, 2.15)
RAMP = .001
GRID = .000025


def coupon_bounds(readings):
    amplitude = readings[0]
    exponent = EXPONENTS
    if len(readings) == 2:
        a, b = readings
        exponent = max(EXPONENTS[0], log(b[0]/a[1], 2.)), min(EXPONENTS[1], log(b[1]/a[0], 2.))
        if exponent[0] > exponent[1]:
            raise ValueError("Rate coupons disagree with the declared envelope")
    return amplitude, exponent


def spatial(x, gap, location):
    if location == "elastic":
        return 0.
    start = gap if location == "stage" else 0.
    return min(1., max(0., (x-start) / RAMP))


def damping(velocity, x, gap, location, amplitude, exponent):
    return amplitude * spatial(x, gap, location) * (max(0., velocity) / REFERENCE)**exponent


def elastic(x, spring, gap, growth):
    return spring * (max(0., x) + growth * max(0., x-gap))


def peak_envelope(speed, calibration, cap, active, ratio, location, resistance, step=GRID):
    """Enclose every trajectory with nonnegative, monotone loading resistance."""
    mass_lo, mass_hi = calibration["mass"]
    k_lo, k_hi = calibration["spring"]
    gap_lo, gap_hi = calibration["gap"]
    f_lo, f_hi = calibration["stage_factor"]
    brake_lo, brake_hi = calibration["brake"]
    energy_lo = arrival_energy(speed, mass_lo, brake_hi, cap, active)
    energy_hi = arrival_energy(speed, mass_hi, brake_lo, cap, active)
    amp, exponents = resistance
    grow_lo, grow_hi = (ratio-1) * f_lo, (ratio-1) * f_hi

    def force(x, state, upper):
        reference = sqrt(2 * state / (mass_lo if upper else mass_hi)) / REFERENCE
        p_lo, p_hi = exponents
        if upper:
            return elastic(x, k_hi, gap_lo, grow_hi) + amp[1] * spatial(x, gap_lo, location) * reference**(
                p_hi if reference >= 1 else p_lo)
        return elastic(x, k_lo, gap_hi, grow_lo) + amp[0] * spatial(x, gap_hi, location) * reference**(
            p_lo if reference >= 1 else p_hi)

    lower, upper, stop_lo = 0., 0., 0.
    for tick in range(20000):
        if energy_hi <= 0:
            return {"peak": (lower, upper), "stop": (stop_lo, tick * step)}
        x0, x1 = tick * step, (tick + 1) * step
        new_upper = force(x1, energy_hi, True)
        upper = max(upper, new_upper)
        if energy_lo > 0:
            stop_lo = x0
            lower = max(lower, force(x0, energy_lo, False))
        # On a loading cell K is decreasing and the force envelope increases in K and x.
        next_lo = max(0., energy_lo - step * new_upper - 1e-14)
        energy_hi = max(0., energy_hi - step * force(x0, next_lo, False) + 1e-14)
        energy_lo = next_lo
    raise ArithmeticError("Could not enclose first rest")
