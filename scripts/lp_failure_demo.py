"""Full-grid primal LP solved with scipy/HiGHS versus the certified convex solver (twochannel.two_channel).
Primal (non-causal class): max sum mu_k |T_k|^2  s.t. sum mu_k w_k <= E^2, sum mu_k |G_ik|^2 <= d_i^2, mu >= 0.
Variants: (U) unscaled; (C) column scaling mu_k' = mu_k w_k / E^2; (R) row scaling (divide row i by d_i^2) + (C).
Nitrification nu = 1, b = b1, boundary target, beta = 1, tc = 1, both channels, equal delta.
"""
from _paths import RESDIR, SCRIPTS, DATA
import sys, numpy as np, json
import twochannel as bc
from scipy.optimize import linprog
w = bc.wgrid(); b = bc.B1[1.0]; g1, g2 = bc.G12(b, w); pw = bc.prior(w, 1, 1); T = np.ones_like(w)
A1, A2 = np.abs(g1) ** 2, np.abs(g2) ** 2
out = []
for d in [1e-3, 1e-5, 1e-7, 1e-8, 1e-9]:
    ref_up, ref_lo = bc.two_channel(g1, g2, T, pw, 1.0, d, d)[:2]
    row = dict(d=d, certified=[ref_lo, ref_up])
    for lab in ['U', 'C', 'R']:
        if lab == 'U':
            c = -T ** 2; Aub = np.vstack([pw, A1, A2]); bub = np.array([1.0, d * d, d * d]); sc = np.ones_like(w)
        elif lab == 'C':
            sc = 1 / pw; c = -T ** 2 * sc; Aub = np.vstack([pw * sc, A1 * sc, A2 * sc]); bub = np.array([1.0, d * d, d * d])
        else:
            sc = 1 / pw; c = -T ** 2 * sc; Aub = np.vstack([pw * sc, A1 * sc / d ** 2, A2 * sc / d ** 2]); bub = np.array([1.0, 1.0, 1.0])
        try:
            r = linprog(c, A_ub=Aub, b_ub=bub, bounds=(0, None), method='highs')
            if r.status == 0:
                mu = r.x * sc
                viol = max(mu @ pw - 1, mu @ A1 - d * d, mu @ A2 - d * d)
                val = np.sqrt(max(-r.fun, 0)); row[lab] = dict(value=val, status=r.status, max_violation=float(viol), msg=r.message[:60])
            else:
                row[lab] = dict(value=None, status=r.status, msg=r.message[:80])
        except Exception as ex:
            row[lab] = dict(value=None, status='exception', msg=str(ex)[:80])
    out.append(row)
    print("d=%.0e certified [%.6f, %.6f] | " % (d, ref_lo, ref_up) + ' | '.join(
        "%s: %s" % (k, ('%.6f (viol %.1e)' % (row[k]['value'], row[k]['max_violation'])) if row[k].get('value') is not None else 'FAIL status %s %s' % (row[k]['status'], row[k]['msg'])) for k in 'UCR'))
json.dump(out, open(RESDIR + 'lp_failure_demo.json', 'w'), indent=1)
