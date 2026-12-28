"""Width of the near-blind band with each edge located by root finding.
A band edge taken as the last point of a log-spaced offset grid (300 points over 14 decades, step factor ~1.114)
inside the band biases the width low by up to ~11 %.  Here each edge is found by
brentq on e_dau(b1 + x) - level, with the same local frequency grid plus 20001 pts in w0(1 +- 1%).
level and e_ref are taken from near_blind_band.json (e_ref is a median far from b1, so it is not affected).
"""
from _paths import RESDIR, SCRIPTS, DATA
import numpy as np, json, sys
from scipy.optimize import brentq
from onelayer import gamma, e_single
D, v, R, kap, y, E = 0.18, 1.0, [2.0, 1.0], [0.01, 0.1], 1.0, 1.0
old = json.load(open(RESDIR + 'near_blind_band.json'))
out = {}
for nu in ['1.0', '0.8']:
    P = old[nu]; b1, w0, c = P['b1'], P['w0'], P['c']; nuf = float(nu)
    G2 = lambda b, w: gamma(b, np.atleast_1d(w), D, v, R, kap, y, nuf)[1]
    hb, hw = 1e-7 * b1, 1e-9
    A = (G2(b1 + hb, w0)[0] - G2(b1 - hb, w0)[0]) / (2 * hb)
    B = (G2(b1, w0 + hw)[0] - G2(b1, w0 - hw)[0]) / (2 * hw)
    wg = np.unique(np.concatenate([[0.0], np.logspace(-5, 3, 4000), w0 * (1 + np.linspace(-0.05, 0.05, 2001)),
                                   w0 * (1 + np.linspace(-0.01, 0.01, 20001))]))
    def edau(x, d):
        b = b1 + x
        dws = -(A * x * np.conj(B)).real / abs(B) ** 2; sc = max(abs(x) * abs(A) / abs(B), 1e-15)
        wl = w0 + dws + sc * np.concatenate([np.linspace(-20, 20, 401), np.logspace(1.3, 6, 100), -np.logspace(1.3, 6, 100)])
        w = np.unique(np.concatenate([wg, wl[wl > 0]]))
        g2 = gamma(b, w, D, v, R, kap, y, nuf)[1]
        return float(e_single(g2, np.ones_like(w), 1 + w ** 2, E, [d])[0])
    rows = []
    for r in P['rows']:
        d, lev = r['delta'], r['level']; pred = 2 * d / (c * lev); h = pred / 2
        f = lambda x: edau(x, d) - lev
        try:
            xr = brentq(f, 0.5 * h, min(4 * h, 2.9), xtol=1e-12 * max(h, 1e-6) + 1e-14)
            xl = brentq(f, -min(4 * h, 2.9), -0.5 * h, xtol=1e-12 * max(h, 1e-6) + 1e-14)
            wd = xr - xl
        except ValueError:
            xr = xl = wd = float('nan')
        rows.append(dict(delta=d, level=lev, width=wd, pred=pred, ratio=wd / pred, old_width=r['width_half_floor'],
                         right=xr, left=xl))
        print("nu=%s d=%.0e: width=%.5g cm  pred=%.5g  ratio=%.4f  (old %.4f)  centre %.2e"
              % (nu, d, wd, pred, wd / pred, r['ratio'], (xr + xl) / 2))
    out[nu] = rows
json.dump(out, open(RESDIR + 'near_blind_band_local.json', 'w'), indent=1)
