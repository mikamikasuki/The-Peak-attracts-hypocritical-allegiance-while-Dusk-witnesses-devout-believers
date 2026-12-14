"""Static calibration intervals and the staged-spring forecast."""
from math import ceil, floor, fsum, sqrt
from dusk_audit.progressive_contact import (ACTIVATION, CAP_FRACTION, DELTA, arrival_energy, bounds, expected_weights, load, midpoint, peak_box, root, subtract, work_peak)
RATIOS = (1, 3, 7, 13, 25)
STEPS = (.0001, .00005)


def quantize(value, step):
    return round(floor(value / step + 0.5) * step, 10)


def interval(value, half_step):
    return value - half_step, value + half_step


def partial_weights(ranks, n):
    from itertools import combinations

    result = []
    for budget in range(1, n + 1):
        subsets = list(combinations(range(n), budget))
        choices = [next((j for j in ranks if j in draw), None) for draw in subsets]
        result.append([choices.count(j) / len(choices) for j in range(n)])
    return result


def forecast_scene(request, calibration, speeds):
    anchor = request["reference_speed_m_s"]
    cap = anchor * CAP_FRACTION
    valid = [i for i, speed in enumerate(speeds) if speed is not None]
    ranks = {
        "target": sorted(valid, key=lambda i: (round(abs(speeds[i] - anchor), 12), i)),
        "fastest": sorted(valid, key=lambda i: (-speeds[i], i)),
    }
    weights = {name: expected_weights(rank) if len(rank) == len(speeds) else partial_weights(rank, len(speeds))
               for name, rank in ranks.items()}
    m, k, g, b, sf = [midpoint(calibration[name]) for name in ("mass", "spring", "gap", "brake", "stage_factor")]

    def predict(active, ratio, with_gap=True):
        installed = 1 + (ratio - 1) * sf
        energies = [arrival_energy(speed, m, b, cap, active) if speed is not None else 0. for speed in speeds]
        point = [load(energy, k, g, installed) for energy in energies]
        interval_bounds = [peak_box(speed, calibration, cap, active, ratio, gap_known=with_gap)
                           if speed is not None else (0., 0.) for speed in speeds]
        return energies, point, interval_bounds

    def slope(active, ratio, with_gap=True):
        d = subtract(weights["target"][0], weights["target"][-1])
        _, point, boxes = predict(active, ratio, with_gap)
        return fsum(w * x for w, x in zip(d, point, strict=True)), bounds(d, boxes)

    roots, readings, experiments = {}, {}, []
    for active in (0, 1):
        seeds = list(ACTIVATION)
        critical = bracket = None
        selected_unengaged = bool(valid)
        if selected_unengaged:
            winner = ranks["target"][0]
            speed = speeds[winner]
            el = arrival_energy(speed, calibration["mass"][1], calibration["brake"][0], cap, active)
            selected_unengaged = el < calibration["spring"][0] * calibration["gap"][0]**2 / 2
        if selected_unengaged and len(valid) == len(speeds):
            critical = root(lambda ratio: slope(active, ratio)[0])
            if critical is not None:
                seeds.extend(round(max(1., min(25., critical + offset)), 7) for offset in (-.20, .20))
                left = root(lambda ratio: slope(active, ratio)[1][0])
                right = root(lambda ratio: slope(active, ratio)[1][1])
                if left is not None and right is not None:
                    bracket = left, right
        roots[str(active)] = {"nominal": critical, "certified_bracket": bracket, "winner_below_stage": selected_unengaged}
        for ratio in sorted(set(seeds)):
            energies, point, box = predict(active, ratio)
            installed = 1 + (ratio - 1) * sf
            work = [work_peak(x, k, g, installed) for x in energies]
            displacements = [0., .004, g, g + .003, g + .008]
            forces = [k * (x + (installed - 1) * max(0., x - g)) for x in displacements]
            global_spring = fsum(x * f for x, f in zip(displacements, forces, strict=True)) / fsum(x*x for x in displacements)
            linear = [sqrt(2 * global_spring * x) for x in energies]
            label = f"{active}:{ratio}"
            readings[label] = {"nominal_peak": point, "peak_box": box, "work_peak": work, "linear_peak": linear,
                               "target_slope_without_spacer": slope(active, ratio, False)[1]}
            experiments.append({"active": active, "ratio": ratio, "key": label})
    return {"id": request["id"], "legal_speeds": speeds, "ranks": ranks, "weights": weights, "configuration": request,
            "roots": roots, "cases": experiments, "readings": readings}
