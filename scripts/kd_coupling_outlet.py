"""(1) Misspecified K_d: R_1 wrong AND kappa_1 = R_1 k_1 co-moves (k_1 from batch DT50 kept),
vs R_1 wrong with kappa_1 fixed.  nu = 1, ROBIN inlet, one layer nitrification, b = 20 cm (and b = 10), boundary target,
E = 1, beta = 1, tc = 1.  Exact worst case of the model-optimal multiplier method (worst-case lemma) applied to true data,
for the parent channel and the daughter channel; B_inf = E sup |T||eps|/w^{1/2}, eps = Gamma/Gamma~ - 1.
(2) Outlet boundary: finite column [0, Lc], zero-gradient outlet c'(Lc) = 0, Robin inlet: shift of the first blind depth.
"""
from _paths import RESDIR, SCRIPTS, DATA
import sys, json, numpy as np
from onelayer import gamma, method_alpha, worst_case, lam, mum
D, v, R, kap, y = 0.18, 1.0, [2.0, 1.0], [0.01, 0.1], 1.0
k = [kap[0] / R[0], kap[1] / R[1]]
W = np.concatenate([[0.0], np.logspace(-5, 3, 2500)]); W0 = 1 + W ** 2; E = 1.0
deltas = [1e-2, 1e-3, 1e-4, 1e-6, 1e-8]
out = {'kd_coupling': {}, 'outlet': {}}
def G(b, Rr, kk):
    return gamma(b, W, D, v, Rr, kk, y, 1.0, robin=True)
for b in [10.0, 20.0]:
    Gt = G(b, R, kap)
    for ch, lab in [(0, 'parent'), (1, 'daughter')]:
        for fac in [1.3, 0.7]:
            for mode in ['R only (kappa fixed)', 'R and kappa=R k']:
                Rm = [R[0] * fac, R[1]]; km = [kap[0] * fac if 'k' in mode.split('=')[-1] and 'and' in mode else kap[0], kap[1]]
                Gm = G(b, Rm, km)
                gt, gm = Gt[ch], Gm[ch]
                rows = []
                for d in deltas:
                    a0 = method_alpha(gt, 1.0, W0, E, d); e0 = worst_case(np.abs(1 - a0 * gt) ** 2, np.abs(a0) ** 2, W0, E, d)
                    a = method_alpha(gm, 1.0, W0, E, d); et = worst_case(np.abs(1 - a * gt) ** 2, np.abs(a) ** 2, W0, E, d)
                    rows.append((d, e0, et))
                ok = (np.abs(gm) > 1e-280) & (np.abs(gt) > 1e-280)       # both representable (beyond this range the ratio follows from its asymptotic expansion)
                with np.errstate(all='ignore'):
                    binf = float(np.max(np.abs(gt[ok] / gm[ok] - 1) / np.sqrt(W0[ok])))
                    rmax = float(np.max(np.abs(gt[ok] / gm[ok]))); wmax = float(W[ok].max())
                key = 'b=%g %s R1x%.1f %s' % (b, lab, fac, mode)
                out['kd_coupling'][key] = dict(rows=rows, Binf=binf, sup_ratio=rmax, wmax=wmax)
                print('%-52s e/e~: ' % key + ' '.join('%.3f/%.3f' % (r[1], r[2]) for r in rows) + '  B_inf=%.3g  sup|G/G~|=%.3g (w<=%.3g)' % (binf, rmax, wmax))

# ---------------- (3) outlet: finite column, c'(Lc) = 0, Robin inlet
def F_fin(z, b, Lc):
    s = np.sqrt(v * v + 4 * D * z); mm = (v - s) / (2 * D); mp_ = (v + s) / (2 * D)
    # c = A e^{mm x} + B e^{mp x}; c'(Lc)=0: B = -A (mm/mp) e^{(mm-mp)Lc}; inlet v c - D c' = v
    r = -(mm / mp_) * np.exp((mm - mp_) * Lc)
    num = np.exp(mm * b) - (mm / mp_) * np.exp(mm * Lc + mp_ * (b - Lc))        # e^{mm b} + r e^{mp b}
    den = (v - D * mm) + r * (v - D * mp_)
    return v * num / den
def G2fin(b, w, Lc):
    s = lam(np.atleast_1d(w), 1.0); p1 = R[0] * s + kap[0]; p2 = R[1] * s + kap[1]
    f = (lambda z: F_fin(z, b, Lc)) if Lc is not None else (lambda z: np.exp(b * mum(z, D, v)) * 2 * v / (v + np.sqrt(v * v + 4 * D * z)))
    return -y * kap[0] * (f(p2) - f(p1)) / (p2 - p1)
def root(Lc, z0=(15.259145721162989, 0.42558160379362797)):
    z = np.array(z0, float)
    for _ in range(60):
        f0 = G2fin(z[0], z[1], Lc)[0]; hb, hw = 1e-6, 1e-8
        A = (G2fin(z[0] + hb, z[1], Lc)[0] - G2fin(z[0] - hb, z[1], Lc)[0]) / (2 * hb)
        B = (G2fin(z[0], z[1] + hw, Lc)[0] - G2fin(z[0], z[1] - hw, Lc)[0]) / (2 * hw)
        step = np.linalg.solve(np.array([[A.real, B.real], [A.imag, B.imag]]), [f0.real, f0.imag]); z = z - step
        if np.abs(step).max() < 1e-13: break
    return z
zinf = root(None)
print('semi-infinite Robin: b1 = %.6f, w = %.6f' % tuple(zinf))
for Lc in [15.5, 15.75, 16.26, 17.26, 20.26, 30.0]:
    z = root(Lc)
    # relative change of the parent symbol at b = b1 - 0 (sensor) at w0 due to the outlet
    g1i = np.exp(zinf[0] * mum(R[0] * lam(np.array([zinf[1]]), 1.0) + kap[0], D, v))
    out['outlet'][str(Lc)] = dict(b1=float(z[0]), w=float(z[1]), shift=float(z[0] - zinf[0]))
    print('Lc = %6.2f cm (outlet %.2f cm below the blind depth): b1 = %.6f (shift %+.2e cm), w = %.6f' % (Lc, Lc - zinf[0], z[0], z[0] - zinf[0], z[1]))
json.dump(out, open(RESDIR + 'kd_coupling_outlet.json', 'w'), indent=1, default=float)
