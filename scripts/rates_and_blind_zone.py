"""Local rates, blind zone under relative noise, two-layer flux-inlet blind depths.
 (1) Hoelder / Lipschitz local exponents (rate theorem(ii)-(iii)) with certified single-channel bounds:
     lower = exact grid value (upper concave envelope = grid LP), upper = dual (l0, l1) re-checked on a 4x refined grid.
     Diffusive test set, one layer: D = v = 5, R = (2,1), kappa = (0.1, 0.5), y = 1, nu = 0.8, beta = 1, E = 1, b = 50, T = Gamma_1(x0), x0 = 25, 40.
 (2) blind-zone width under equal RELATIVE noise (model MR), nu = 1, ROBIN inlet, nitrification, daughter only, boundary target.
 (3) two-layer Robin blind depths (closed form of flux-inlet transfer-symbol lemma(a), mpmath), two nitrification examples, checked by brute force.
"""
from _paths import RESDIR, SCRIPTS, DATA
import sys, json, numpy as np, mpmath as mp
import twochannel as bc
from onelayer import gamma, e_single
from scipy.optimize import brentq
OUT = {}
log = open(RESDIR + 'rates_and_blind_zone.log', 'w')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()

# ------------------------------------------------------------------ (1) Hoelder
def cert_single(G, T, w, E, d, Gf, Tf, wf):
    A, TT = np.abs(G) ** 2, np.abs(T) ** 2
    lo_val = float(e_single(G, T, w, E, [d])[0])
    V = lambda u: E ** 2 * max(np.max((TT - np.exp(u) * A) / w), 0.0) + np.exp(u) * d * d
    val, u = bc.golden(V, -60, 2 * np.log(1 / d) + 40, n0=81, it=90)
    l1 = np.exp(u)
    l0 = max(np.max((TT - l1 * A) / w), 0.0)
    # (a) keep l1, raise l0 to cover the refined grid; (b) scale (l0, l1) by s = max_refined |T|^2 / Lambda (s4_lp certify)
    l0f = max(np.max((np.abs(Tf) ** 2 - l1 * np.abs(Gf) ** 2) / wf), 0.0)
    upa = np.sqrt(l0f * E ** 2 + l1 * d * d)
    Lam = l0 * wf + l1 * np.abs(Gf) ** 2
    with np.errstate(divide='ignore', invalid='ignore'):
        rat = np.where(np.abs(Tf) > 0, np.abs(Tf) ** 2 / Lam, 0.0)
    sfac = max(1.0, np.nanmax(rat))
    upb = np.sqrt(sfac * (l0 * E ** 2 + l1 * d * d))
    return lo_val, np.sqrt(val), min(upa, upb)
Dp, vp, Rp, kp = 5.0, 5.0, [2.0, 1.0], [0.1, 0.5]
ws = np.unique(np.concatenate([[0.0], np.logspace(-4, 5, 4000)]))
wf = np.unique(np.concatenate([ws, 0.5 * (ws[1:] + ws[:-1]), 0.25 * (3 * ws[1:] + ws[:-1]), 0.25 * (ws[1:] + 3 * ws[:-1])]))
pw, pwf = bc.prior(ws, 1, 1), bc.prior(wf, 1, 1)
g = gamma(50.0, ws, Dp, vp, Rp, kp, 1.0, 0.8); gf = gamma(50.0, wf, Dp, vp, Rp, kp, 1.0, 0.8)
DL = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14, 1e-16, 1e-20, 1e-24]
OUT['holder'] = {}
for x0 in [25.0, 40.0]:
    T = gamma(x0, ws, Dp, vp, Rp, kp, 1.0, 0.8)[0]; Tf = gamma(x0, wf, Dp, vp, Rp, kp, 1.0, 0.8)[0]
    rows = []; prev = None
    for d in DL:
        r = {}
        for ch, lab in [(0, 'par'), (1, 'dau')]:
            lo_, mid, up = cert_single(g[ch], T, pw, 1.0, d, gf[ch], Tf, pwf)
            r[lab] = (lo_, up)
        row = dict(d=d, par=r['par'], dau=r['dau'])
        if prev is not None:
            for lab in ['par', 'dau']:
                # certified range of the local exponent ln(e_prev/e)/ln(d_prev/d)
                lp_ = np.log(prev[lab][0] / r[lab][1]) / np.log(prev['d'] / d); hp = np.log(prev[lab][1] / r[lab][0]) / np.log(prev['d'] / d)
                row['exp_' + lab] = (lp_, hp)
        rows.append(row); prev = row
        P('x0=%g d=%.0e  par [%.6g, %.6g]  dau [%.6g, %.6g]' % (x0, d, *r['par'], *r['dau']) +
          ('  exponents par [%.3f, %.3f] dau [%.3f, %.3f]  dau/d=%.5g' % (*row['exp_par'], *row['exp_dau'], r['dau'][1] / d) if 'exp_par' in row else ''))
    OUT['holder'][str(x0)] = rows

# ------------------------------------------------------------------ (2) MR blind zone, Robin, nu = 1
D, v, R, kap, y = bc.D, bc.v, bc.R, bc.kap, bc.y
bR, wR = 15.259145721162989, 0.42558160379362797
G2R = lambda bb, ww: gamma(bb, np.atleast_1d(np.asarray(ww, float)), D, v, R, kap, y, 1.0, robin=True)[1]
# refine the Robin zero (b, w) by Newton
z = np.array([bR, wR])
for _ in range(30):
    f0 = G2R(z[0], z[1])[0]; hb, hw = 1e-7 * z[0], 1e-9
    A = (G2R(z[0] + hb, z[1])[0] - G2R(z[0] - hb, z[1])[0]) / (2 * hb); B = (G2R(z[0], z[1] + hw)[0] - G2R(z[0], z[1] - hw)[0]) / (2 * hw)
    z = z - np.linalg.solve(np.array([[A.real, B.real], [A.imag, B.imag]]), [f0.real, f0.imag])
bR, wR = z; cR = abs((A * np.conj(B)).imag) / abs(B); FR = (1 + wR ** 2) ** -0.5
P('Robin zero: b1 = %.6f cm, w = %.6f, c = %.5g cm^-1, floor F = %.5f' % (bR, wR, cR, FR))
wg = bc.wgrid([wR * (1 + np.linspace(-0.05, 0.05, 2001)), wR * (1 + np.linspace(-0.01, 0.01, 20001))])
def edauR(bb, d):
    x = bb - bR; dws = -(A * x * np.conj(B)).real / abs(B) ** 2; sc = max(abs(x) * abs(A) / abs(B), 1e-15)
    wl = wR + dws + sc * np.concatenate([np.linspace(-20, 20, 401), np.logspace(1.3, 6, 100), -np.logspace(1.3, 6, 100)])
    w = np.unique(np.concatenate([wg, wl[wl > 0]]))
    return float(e_single(G2R(bb, w), np.ones_like(w), bc.prior(w, 1, 1), 1.0, [d])[0])
fh = bc.pulse_hat(wg); nf = bc.l2w(np.sqrt(bc.prior(wg, 1, 1)) * fh, wg)
r2 = bc.l2w(G2R(bR, wg) * fh, wg) / nf
r1 = bc.l2w(gamma(bR, wg, D, v, R, kap, y, 1.0, robin=True)[0] * fh, wg) / nf
P('Robin, typical sin^2 24 h input at b1: r_par = %.4f, r_dau = %.4f' % (r1, r2))
OUT['mr_robin'] = dict(b1=bR, w1=wR, c=cR, F=FR, r1=r1, r2=r2, rows=[])
for eta in [5e-2, 2e-2, 1e-2, 5e-3, 1e-3]:
    d = eta * r2
    eref = float(np.median([edauR(bR + s * xx, d) for xx in (2.0, 2.25, 2.5, 2.75, 3.0) for s in (-1, 1)]))
    e0 = edauR(bR, d); lev = eref + 0.5 * (FR - eref)
    def width(level):
        f = lambda xx: edauR(bR + xx, d) - level
        try:
            return brentq(f, 1e-6, 2.9, xtol=1e-7) - brentq(f, -2.9, -1e-6, xtol=1e-7)
        except ValueError:
            return float('nan')
    wh = width(lev) if e0 > lev else float('nan')
    # zone where the daughter error exceeds the far level by >= 5 %, scanned on |b - b1| <= 6 cm (far level = e at 5-6 cm)
    xs = np.linspace(-6, 6, 481); es = np.array([edauR(bR + xx, d) for xx in xs]); efar = np.median(es[np.abs(xs) >= 5])
    inz = es >= 1.05 * efar; w5 = float(xs[inz].max() - xs[inz].min()) if inz.any() else 0.0
    row = dict(eta=eta, d_dau=d, eref=eref, e_b1=e0, excess=e0 / eref - 1, width_half=wh, width_5pct=w5, e_far=float(efar), pred=2 * d / (cR * lev))
    OUT['mr_robin']['rows'].append(row)
    P('MR Robin eta=%.0e (delta_dau/E=%.2e): e_dau(b1)=%.4f e_ref=%.4f excess=%.1f%%  width(half-level)=%.4g cm (pred %.4g)  width(e >= 1.05 e_far, scan +-6 cm)=%.3g cm (e_far=%.4f)'
      % (eta, d, e0, eref, 100 * (e0 / eref - 1), wh, 2 * d / (cR * lev), w5, efar))

# ------------------------------------------------------------------ (3) two-layer Robin blind depths
from mpsymbol import Layer, lam_of, matfun_bidiag, lower_inv, symbol
mp.mp.dps = 30
from chainsideways.analysis.flux_inlet import closed_robin, brute_robin
mp.mp.dps = 30
def G2_two(b, w, L1, L2, a, robin):
    if robin: return closed_robin(w, 1.0, L1, L2, a, [b])[0][0][1]
    return symbol(w, 1.0, L1, L2, a, [b])[0][1]
cfgs = {
 'A (s2_blind: surface D=0.25, phi=0.45, R=(3,1.2), kappa=(0.05,0.3), a=20)':
   (Layer(0.25, 0.35 / 0.45, 0.45, [3, 1.2], [0.05, 0.3], [1.0]), Layer(0.18, 1.0, 0.35, [2, 1], [0.01, 0.1], [1.0]), 20.0,
    [35.168, 52.380, 69.088, 85.437, 101.54, 117.48]),
 'B (E6: surface D=0.18, phi=1, R=(3,1), kappa=(0.03,0.2), a=10)':
   (Layer(0.18, 1.0, 1.0, [3, 1], [0.03, 0.2], [1.0]), Layer(0.18, 1.0, 1.0, [2, 1], [0.01, 0.1], [1.0]), 10.0,
    [24.284, 40.080, 55.713, 71.262, 86.763])}
OUT['two_layer_robin'] = {}
for name, (L1, L2, a, bD) in cfgs.items():
    rows = []
    for b0 in bD:
        sol = {}
        wsc = [mp.mpf(0.2) + k * mp.mpf(0.002) for k in range(201)]
        def rho(ww):
            G = symbol(ww, 1.0, L1, L2, a, [mp.mpf(b0)])[0]; return abs(G[1] / G[0])
        wst = min(wsc, key=rho)
        for robin in (False, True):
            st = (sol[False] if robin else (mp.mpf(b0), wst))
            fun = lambda bb, ww: (mp.re(G2_two(bb, ww, L1, L2, a, robin)), mp.im(G2_two(bb, ww, L1, L2, a, robin)))
            try:
                r = mp.findroot(lambda bb, ww: fun(bb, ww), st, tol=1e-20, maxsteps=60)
                sol[robin] = (r[0], r[1])
            except Exception as ex:
                sol[robin] = (mp.nan, mp.nan)
        bR2, wR2 = sol[True]
        # brute-force check of |G2^R| at the root relative to |G2^R| at 0.97 b
        mp.mp.dps = 60
        try:
            gb = brute_robin(wR2, 1.0, L1, L2, a, [bR2, 0.97 * bR2]); rel = abs(gb[0][1]) / abs(gb[1][1])
        except Exception:
            rel = mp.nan
        mp.mp.dps = 30
        assert abs(float(sol[False][0]) - b0) < 0.05 and abs(float(bR2) - b0) < 3, (b0, sol)
        rows.append(dict(bD=float(sol[False][0]), wD=float(sol[False][1]), bR=float(bR2), wR=float(wR2), shift=float(bR2 - sol[False][0]), brute_rel=float(rel)))
        P('%s: Dirichlet b=%.4f (w=%.5f) -> Robin b=%.4f (w=%.5f), shift %.4f cm; brute |G2^R(b)|/|G2^R(0.97b)| = %.1e'
          % (name[:1], rows[-1]['bD'], rows[-1]['wD'], rows[-1]['bR'], rows[-1]['wR'], rows[-1]['shift'], rel))
    OUT['two_layer_robin'][name] = rows
json.dump(OUT, open(RESDIR + 'rates_and_blind_zone.json', 'w'), indent=1, default=float)
