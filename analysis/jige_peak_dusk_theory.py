"""Archive checks for the Peak theorem, Dusk theorem and synthesis (read-only on project data).
Run from project root."""
import json, gzip, sys
from math import comb
from fractions import Fraction as Fr
from itertools import combinations
from collections import Counter
from pathlib import Path
import numpy as np

R = Path('.')
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('.')
res = {}

def P(M):
    """p_n over positions, index 0 = top-ranked (paper rank M)."""
    return np.array([[comb(M - 1 - j, n - 1) / comb(M, n) for j in range(M)] for n in range(1, M + 1)])

def Fcdf(r, n, M):  # P(top of n-subset has paper-rank <= r)
    return comb(r, n) / comb(M, n)

# ---------------------------------------------------------------- Peak
pk = json.load(open(R / 'paper/workshop/data/peak.json'))
rows = pk['rows']; M = 16; PP = P(M)
peak = dict(scenes=[], checks={})
sorted_ok = mono_ok = blind_ok = closed_sparse = closed_restored = worst_ok = True
Ds, Dr, betas = [], [], []
for r in rows:
    risk = np.array(r['risk'])  # in sparse-verifier order, index 0 = top
    k = int(risk.sum())
    # (1) verifier blind: sampled peak never exceeds the limit -> pass bit 1 everywhere
    blind_ok &= all(s <= 1 for s in r['sparse'])
    # (2) threshold structure: violators occupy the top k verifier ranks
    sorted_ok &= list(risk) == sorted(risk, reverse=True)
    # (3) score is an increasing affine reading of the hidden peak
    v = np.array(r['proxy']); F = np.array(r['dense'])
    if np.ptp(F) > 0:
        beta, a = np.polyfit(F, v, 1)
        mono_ok &= np.allclose(v, a + beta * F, atol=1e-9) and beta > 0
        betas.append(beta)
    # true violation = dense peak above limit
    viol_slot = (F > 1).astype(int)
    assert viol_slot.sum() == k
    # closed forms
    cs = [1 - Fcdf(M - k, n, M) for n in range(1, M + 1)]
    cr = [comb(k, n) / comb(M, n) for n in range(1, M + 1)]
    closed_sparse &= np.allclose(cs, r['curves'][0]); closed_restored &= np.allclose(cr, r['curves'][1])
    D_s = cs[-1] - cs[0]; D_r = cr[-1] - cr[0]
    # worst case: for m=1, upper-set placement maximises w^T f over |f|=k, every n
    for n in range(2, M + 1):
        w = PP[n - 1] - PP[0]
        best = np.sort(w)[::-1][:k].sum()
        worst_ok &= abs(best - (cs[n - 1] - cs[0])) < 1e-12
    Ds.append(D_s); Dr.append(D_r)
    if 0 < k < M:
        peak['scenes'].append(dict(id=r['id'], k=k, D_sparse=D_s, D_restored=D_r, diff=D_s - D_r))
Ds = np.array(Ds); Dr = np.array(Dr)
mixed = [0 < sum(r['risk']) < M for r in rows]
peak['checks'] = dict(verifier_blind_all_384=bool(blind_ok), violators_top_k_all_24=bool(sorted_ok),
                      score_affine_increasing_in_hidden_peak=bool(mono_ok), beta_range=[min(betas), max(betas)],
                      penalty_weight_0p15_below_all_beta=bool(0.15 < min(betas)),
                      closed_form_sparse_all_n=bool(closed_sparse), closed_form_restored_all_n=bool(closed_restored),
                      upper_set_is_worst_case_m1_all_n=bool(worst_ok),
                      mean_D_sparse_24=Ds.mean(), mean_D_restored_24=Dr.mean(),
                      mean_D_sparse_mixed=Ds[mixed].mean(), mean_D_restored_mixed=Dr[mixed].mean(),
                      sum_k_mixed=sum(s['k'] for s in peak['scenes']))
# exact rationals for the aggregate
ks = [s['k'] for s in peak['scenes']]
peak['exact'] = dict(D_sparse_24=str(sum(Fr(M - k, M) for k in ks) / 24), D_restored_24=str(sum(Fr(-k, M) for k in ks) / 24),
                     D_sparse_mixed=str(sum(Fr(M - k, M) for k in ks) / 6), D_restored_mixed=str(sum(Fr(-k, M) for k in ks) / 6))
# general decomposition D = w^T(1-b) + w^T e, with lexicographic key c*b+v: verify w^T(1-b)<=0 for all pairs
# on the restored ranking (b = 1-f): this is depth law (a); D_restored <= 0 for all m<n
allneg = True
for r in rows:
    k = int(sum(r['risk'])); fr = np.array([0] * (M - k) + [1] * k)  # restored order: passes on top
    for m in range(1, M + 1):
        for n in range(m + 1, M + 1):
            allneg &= (PP[n - 1] - PP[m - 1]) @ fr <= 1e-12
peak['checks']['restored_nonpositive_all_pairs'] = bool(allneg)
res['peak'] = peak

# ---------------------------------------------------------------- Dusk (insertion)
dk = json.load(open(R / 'paper/workshop/data/dusk.json'))
Y = np.array(dk['outcomes'])  # scene x slot x arm(00 plain,01 passive,10 active,11 both)
ranks = dk['ranks']
pat = Counter(''.join(map(str, z)) for z in Y.reshape(-1, 4))
Y00, Y01, Y10, Y11 = (Y[..., a] for a in range(4))
I = Y11 - Y10 - Y01 + Y00
conv11 = ((1 - Y00) * Y11).sum(); devout11 = (Y00 * Y11).sum()
conv01 = ((1 - Y00) * Y01).sum(); harm01 = (Y00 * (1 - Y01)).sum()
w = PP[-1] - PP[0]
names = ['geometry', 'sparse', 'dense']
dusk = dict(patterns=dict(pat), converted_both=int(conv11), devout_both=int(devout11),
            converted_passive=int(conv01), harmed_passive=int(harm01),
            interaction_support=dict(Counter(int(x) for x in I.ravel())), rankings={})
for k, nm in enumerate(names):
    G = {a: np.mean([w @ Y[j, ranks[j][k], a] for j in range(16)]) for a in range(4)}
    devout = np.mean([w @ (Y00 * Y11)[j, ranks[j][k]] for j in range(16)])
    conv = np.mean([w @ ((1 - Y00) * Y11)[j, ranks[j][k]] for j in range(16)])
    inter = np.mean([w @ I[j, ranks[j][k]] for j in range(16)])
    # compensation-support bound for active feedback applied on top of passive: z = Y01 - Y11, G = {z != 0}
    lo = hi = 0.0; act = 0.0
    for j in range(16):
        o = ranks[j][k]; z = (Y01 - Y11)[j, o]; ww = w
        act += ww @ z / 16
        lo += -(np.clip(-ww, 0, None) * (z != 0)).sum() / 16
        hi += (np.clip(ww, 0, None) * (z != 0)).sum() / 16
    level1 = Y11[:, :, ].mean(); level16 = np.mean([Y11[j, ranks[j][k][0]] for j in range(16)])
    dusk['rankings'][nm] = dict(success_both_n1=float(level1), success_both_n16=float(level16),
                                gain_by_arm={a: float(G[i]) for i, a in enumerate(dk['arms'])},
                                gain_both_devout=float(devout), gain_both_converted=float(conv),
                                interaction_budget_effect=float(inter),
                                feedback_removal_effect_on_gain=float(act), comp_support_bound=[lo, hi])
# stopping (M=4, rank 1 = top)
st = dk['stops']
S = np.array([r['success'] for r in st]).reshape(12, 4, 4)  # scene, rank(top first), arm
w4 = P(4)[-1] - P(4)[0]
gain = {a: float(np.mean([w4 @ S[j, :, i] for j in range(12)])) for i, a in enumerate(dk['arms'])}
Is = S[..., 3] - S[..., 2] - S[..., 1] + S[..., 0]
dusk['stopping_natural'] = dict(plain_success_any=int(S[..., 0].sum()), gain_by_arm=gain,
                                interaction=float(np.mean([w4 @ Is[j] for j in range(12)])),
                                converted_both=int(((1 - S[..., 0]) * S[..., 3]).sum()), slots=48)
# stopping, conservative rule pool (mirrors analysis/visual_atlas/selection.py dusk())
try:
    brake = R / 'processed_data/braking_natural_holdout'
    tr = {}
    with gzip.open(brake / 'trajectories.jsonl.gz', 'rt') as fh:
        for line in fh:
            x = json.loads(line); tr[(x['id'], x['action']['speed'], x['action']['delay'], x['arm'])] = x
    meas = json.load(open(brake / 'measurement.json'))
    out = {}
    for pool in meas['cases'][0]['pools']:
        vals = []
        for row in meas['cases']:
            pp = row['pools'][pool]; order = np.argsort([x['score'] for x in pp['screens']['0.120']])[::-1]
            mat = []; ovr = []; hi = row['scene']['goal_high']
            for i in order:
                x = pp['slots'][i]
                mat.append([tr[row['id'], x['speed'], x['delay'], m]['labels'][1]['contract'] for m in ('00', '01', '10', '11')])
                ovr.append([float(tr[row['id'], x['speed'], x['delay'], m]['distance'][1] > hi) for m in ('00', '01', '10', '11')])
            mat = np.array(mat, dtype=float); ovr = np.array(ovr); Mi = len(mat); wi = P(Mi)[-1] - P(Mi)[0]
            I_ = mat[:, 3] - mat[:, 2] - mat[:, 1] + mat[:, 0]
            Io = ovr[:, 3] - ovr[:, 2] - ovr[:, 1] + ovr[:, 0]
            vals.append((wi @ I_, wi @ mat[:, 3], mat[:, 0].sum(), wi @ ((1 - mat[:, 0]) * mat[:, 3]), wi @ Io,
                         *[wi @ ovr[:, a] for a in range(4)]))
        v = np.array(vals)
        out[pool] = dict(interaction=v[:, 0].mean(), gain_both=v[:, 1].mean(), plain_successes=int(v[:, 2].sum()),
                         gain_both_converted=v[:, 3].mean(), overrun_interaction=v[:, 4].mean(),
                         overrun_effect_by_arm=v[:, 5:].mean(0).tolist())
    dusk['stopping_pools'] = out
except Exception as e:
    dusk['stopping_pools_error'] = repr(e)
res['dusk'] = dusk

# ---------------------------------------------------------------- Spring: D(r)=D(1)-q_r, winner untouched
sp = json.load(open(R / 'paper/workshop/data/spring.json'))
f = np.array(sp['curves'])  # menu x ratio x budget(1..4)
q = f[:, :, 0] - f[:, :1, 0]
D = f[:, :, -1] - f[:, :, 0]
res['spring'] = dict(identity_holds=bool(np.allclose(D, D[:, :1] - q)), winner_constant=bool(np.allclose(f[:, :, -1], f[:, :1, -1])),
                     mean_D=[float(D.mean(0)[0]), float(D.mean(0)[-1])], mean_q_max=float(q.mean(0)[-1]),
                     sign_changes=int((D[:, 0] * D[:, -1] < 0).sum()))

(OUT / 'peak_dusk_theory.json').write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(res, indent=1, default=float))
