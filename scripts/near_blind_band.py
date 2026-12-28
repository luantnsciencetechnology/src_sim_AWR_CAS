"""Width of the near-blind band as a function of delta (fine grid).
One layer, Dirichlet inlet, vG-Cho nitrification, nu = 1 and 0.8 (tau = 1 h), boundary target T = 1, beta = 1, E = 1,
daughter channel only (S = {2}) vs parent only (S = {1}).
Band B(delta) = { b : e_dau(b, delta) >= e_ref + (F - e_ref)/2 }, F = E (1 + w0^2)^(-1/2) the floor at b_1 (rate theorem(iv)),
e_ref(delta) = median of e_dau over 2 <= |b - b1| <= 3 cm (the local regular level).
Prediction (single-atom lower bound + linearisation of Gamma_2 at the simple zero (b1, w0)):
   e_dau(b, delta) >= min(F, delta / m(b)),  m(b) = min_w |Gamma_2(b,w)| ~ c |b - b1|,  c = |Im(A conj(B))| / |B|,
   A = d Gamma_2/db, B = d Gamma_2/dw at (b1, w0)  ==>  width >= 2 delta / (c * level)   (linear in delta; = 4 delta/(c F) when e_ref << F).
Each b gets a local frequency grid around the minimiser w*(b) with spacing scaled to |b - b1| (needed for small delta).
"""
from _paths import RESDIR, SCRIPTS, DATA
import numpy as np, json, sys
from onelayer import gamma, e_single
D, v, R, kap, y, E = 0.18, 1.0, [2.0, 1.0], [0.01, 0.1], 1.0, 1.0
deltas = np.array([1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10])
res = {}
for nu, w0, b1 in [(1.0, 0.426927003894, 15.390597961942369), (0.8, 0.1524361303, 31.577379251481954)]:
    G2 = lambda b, w: gamma(b, np.atleast_1d(w), D, v, R, kap, y, nu)[1]
    # refine (b1, w0) as the zero of Gamma_2 (Newton in 2 real unknowns)
    z = np.array([b1, w0])
    for _ in range(30):
        f = G2(z[0], z[1])[0]; hb, hw = 1e-7 * z[0], 1e-9
        A = (G2(z[0] + hb, z[1])[0] - G2(z[0] - hb, z[1])[0]) / (2 * hb)
        B = (G2(z[0], z[1] + hw)[0] - G2(z[0], z[1] - hw)[0]) / (2 * hw)
        J = np.array([[A.real, B.real], [A.imag, B.imag]]); z = z - np.linalg.solve(J, [f.real, f.imag])
    b1, w0 = z
    c = abs((A * np.conj(B)).imag) / abs(B)
    F = E / np.sqrt(1 + w0 ** 2)
    wg = np.unique(np.concatenate([[0.0], np.logspace(-5, 3, 4000), w0 * (1 + np.linspace(-0.05, 0.05, 2001))]))
    offs = np.concatenate([-np.logspace(-14, 0, 300)[::-1], [0], np.logspace(-14, 0, 300)]) * 3.0
    bs = b1 + offs
    E_d = np.zeros((len(bs), len(deltas))); E_p = np.zeros_like(E_d); M = np.zeros(len(bs))
    for i, b in enumerate(bs):
        # local grid around w*(b): linear model |A db + B dw| minimised at dw* = -Re(A db conj(B))/|B|^2
        db = b - b1; dws = -(A * db * np.conj(B)).real / abs(B) ** 2
        scale = max(abs(db) * abs(A) / abs(B), 1e-15)
        wl = w0 + dws + scale * np.concatenate([np.linspace(-20, 20, 401), np.logspace(1.3, 6, 100), -np.logspace(1.3, 6, 100)])
        w = np.unique(np.concatenate([wg, wl[wl > 0]]))
        g1, g2 = gamma(b, w, D, v, R, kap, y, nu)
        w02 = 1 + w ** 2
        E_d[i] = e_single(g2, np.ones_like(w), w02, E, deltas); E_p[i] = e_single(g1, np.ones_like(w), w02, E, deltas)
        loc = np.abs(w - w0) < 0.05 * w0
        M[i] = np.abs(g2[loc]).min()
    rows = []
    for j, d in enumerate(deltas):
        far = (np.abs(offs) >= 2.0)
        e_ref = float(np.median(E_d[far, j]))          # local regular level of the daughter-only error
        level = e_ref + 0.5 * (F - e_ref)
        inb = E_d[:, j] >= level
        # band edges: last b on each side (grid is symmetric, sorted) with e >= F/2 contiguous around b1
        i0 = len(offs) // 2
        lo = i0
        while lo > 0 and inb[lo - 1]: lo -= 1
        hi = i0
        while hi < len(bs) - 1 and inb[hi + 1]: hi += 1
        width = bs[hi] - bs[lo]
        worse = (E_d[:, j] > E_p[:, j])
        lo2 = i0
        while lo2 > 0 and worse[lo2 - 1]: lo2 -= 1
        hi2 = i0
        while hi2 < len(bs) - 1 and worse[hi2 + 1]: hi2 += 1
        pred = 2 * d / (c * level)
        rows.append(dict(delta=float(d), e_ref=e_ref, level=float(level), width_half_floor=float(width), predicted_lower=float(pred),
                         ratio=float(width / pred), e_dau_at_b1=float(E_d[i0, j]),
                         width_dau_worse_than_par=float(bs[hi2] - bs[lo2]), touches_grid_edge=bool(lo == 0 or hi == len(bs) - 1)))
    ms = np.polyfit(np.log([r['delta'] for r in rows[1:-1]]), np.log([r['width_half_floor'] for r in rows[1:-1]]), 1)[0]
    mcheck = float(np.median(M[np.abs(offs) > 1e-9] / (c * np.abs(offs[np.abs(offs) > 1e-9]))))
    res[str(nu)] = dict(b1=float(b1), w0=float(w0), floor=float(F), c=float(c), slope_loglog=float(ms),
                        min_abs_G2_over_c_db_median=mcheck, rows=rows)
    print("nu=%.1f: b1=%.6f w0=%.6f floor F=%.5f, c=|Im(A B*)|/|B|=%.5g, m(b)/(c|db|) median=%.4f, log-log slope of width=%.4f"
          % (nu, b1, w0, F, c, mcheck, ms))
    for r in rows:
        print("   d=%.0e: e_ref=%.3f; band width(excess>=half)=%.4g cm, predicted >= %.4g (ratio %.3f); e_dau(b1)=%.4f; width(e_dau>e_par)=%.4g cm%s"
              % (r['delta'], r['e_ref'], r['width_half_floor'], r['predicted_lower'], r['ratio'], r['e_dau_at_b1'], r['width_dau_worse_than_par'],
                 "  [band reaches grid edge]" if r['touches_grid_edge'] else ""))
    np.savez_compressed(RESDIR + 'near_blind_band_nu%.1f.npz' % nu, bs=bs, deltas=deltas, E_d=E_d, E_p=E_p, M=M)
json.dump(res, open(RESDIR + 'near_blind_band.json', 'w'), indent=1)
