"""Matched-information decisions from archived cam rows."""
from statistics import mean
from experiments.cam_physics import hull
POLICIES = ("onset", "plateau")
INFORMATION = ("none", *POLICIES, "both")


def adaptive(row, policy, stopping):
    for count, name in enumerate(("none", policy, "both")):
        cell = row[name]
        if stopping(cell) or count == 2:
            return count, cell


def coverage(interval, values):
    return all(interval[0]-1e-9 <= value <= interval[1]+1e-9 for value in values)


def fixed_metrics(cases, method, site):
    result = {"correct_strict": 0, "incorrect_strict": 0, "neutral_correct": 0, "abstain": 0,
              "coverage": 0, "contract_coverage": 0, "minimum_correct": 0, "minimum_wrong": 0,
              "deployments": 0, "unsafe": 0, "smaller_than_full": 0}
    widths = []
    for case in cases:
        cell = case["forecast"][method][site]
        references = case["reference"]
        sign = cell["direction"]
        true = all(ref["direction"] == sign for ref in references)
        if sign in (-1,1):
            result["correct_strict" if true else "incorrect_strict"] += 1
        elif sign == 0:
            result["neutral_correct"] += true
        else:
            result["abstain"] += 1
        widths.append(cell["contrast"][1]-cell["contrast"][0])
        result["coverage"] += coverage(cell["contrast"], [ref["contrast"] for ref in references])
        result["contract_coverage"] += all(coverage(box,[ref["success_curve"][i] for ref in references])
                                            for i,box in enumerate(cell["contract"]))
        if cell["optimal_identified"]:
            right = all(ref["minimum"] == cell["selected"] for ref in references)
            result["minimum_correct" if right else "minimum_wrong"] += 1
        n = cell["selected"]
        if n is not None:
            result["deployments"] += 1
            result["unsafe"] += any(ref["success_curve"][n-1] < 1-1e-12 for ref in references)
            result["smaller_than_full"] += n < 4
    return {**result, "mean_width_n": mean(widths)}


def adaptive_metrics(cases, method, policy, objective):
    measured, hit, wrong, deployed, unsafe, fewer, peak_difference = [], 0, 0, 0, 0, 0, []
    for case in cases:
        ref = case["reference"]
        stop = (lambda c: c["optimal_identified"]) if objective == "budget" else (lambda c: c["direction"] is not None)
        reads, prediction = adaptive(case["forecast"][method], policy, stop)
        measured.append(reads)
        expected = prediction["selected"] if objective == "budget" else prediction["direction"]
        if stop(prediction):
            correct = all(expected == x["minimum" if objective == "budget" else "direction"] for x in ref)
            hit += correct
            wrong += not correct
        n = prediction["selected"]
        if n is not None:
            deployed += 1
            unsafe += any(x["success_curve"][n-1] < 1-1e-12 for x in ref)
            fewer += n < 4
            if all(x["success_curve"][-1] >= 1-1e-12 for x in ref):
                peak_difference.append(ref[-1]["peak_curve"][n-1]-ref[-1]["peak_curve"][-1])
    return {"reads": sum(measured), "read_histogram": [measured.count(i) for i in range(3)], "correct": hit,
            "wrong": wrong, "deployment": deployed, "unsafe": unsafe, "smaller_than_full": fewer,
            "paired_full_feasible_peak_difference_n": mean(peak_difference) if peak_difference else None,
            "paired_full_feasible": len(peak_difference)}


def opposite_pairs(cases, method):
    groups = {}
    for case in cases:
        groups.setdefault((case["scene"],case["gain"]),[]).append(case)
    table = []
    for (scene,gain), pair in groups.items():
        pair = sorted(pair,key=lambda x:x["onset"])
        ref = [r["direction"] for case in pair for r in case["reference"]]
        reference = set(ref) == {-1,1} and ref[0] == ref[1] and ref[2] == ref[3]
        predicted = {site: {case["forecast"][method][site]["direction"] for case in pair} == {-1,1}
                     for site in INFORMATION}
        table.append({"scene": scene,"gain": gain,"reference": reference,"predicted": predicted})
    return {"pairs": len(table), "reference": sum(x["reference"] for x in table),
            "certified": {p:sum(x["reference"] and x["predicted"][p] for x in table) for p in INFORMATION},
            "wrong": {p:sum(not x["reference"] and x["predicted"][p] for x in table) for p in INFORMATION}, "rows": table}


def elastic_numerical_force(energy, k, g, ratio):
    """Integrate the piecewise-linear force numerically, then invert work."""
    def force(x):
        return k*(x+(ratio-1)*max(0.,x-g))

    low, high = 0., (2*energy/k)**.5
    for _ in range(42):
        x = (low+high)/2
        split = min(x,g)
        integrated = split*force(split)/2 + (x-split)*(force(split)+force(x))/2
        if integrated < energy:
            low = x
        else:
            high = x
    return (low+high)/2


def elastic_work_bounds(speed, calibration, treatment, gap_visible=True, subdivisions=1):
    """Bound energy and the force curve before numerical inversion."""
    kl, kh = calibration["spring"]
    gl, gh = calibration["gap" if gap_visible else "spacer_design_range"]
    rl, rh = [1+(treatment-1)*x for x in calibration["stage_factor"]]
    el, eh = [m*speed**2/2 for m in calibration["mass"]]
    padding = 1e-8
    if subdivisions == 1:
        lower_depth = elastic_numerical_force(el,kh,gl,rh)
        upper_depth = elastic_numerical_force(eh,kl,gh,rl)
        return (kl*(lower_depth+(rl-1)*max(0.,lower_depth-gh))-padding,
                kh*(upper_depth+(rh-1)*max(0.,upper_depth-gl))+padding)
    # For fixed k the peak increases in energy and stage ratio and decreases in gap.
    # Preserve the shared k across force and work by partitioning its calibration interval.
    edges = [kl+(kh-kl)*i/subdivisions for i in range(subdivisions+1)]
    subboxes = []
    for a,b in zip(edges,edges[1:]):
        x = elastic_numerical_force(el,b,gh,rl)
        y = elastic_numerical_force(eh,a,gl,rh)
        subboxes.append((a*(x+(rl-1)*max(0.,x-gh))-padding,
                         b*(y+(rh-1)*max(0.,y-gl))+padding))
    return hull(subboxes)
