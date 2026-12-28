"""Noise-regime table, prior sensitivity and unequal noise (Dirichlet inlet).
One layer, nitrification, nu = 1, E = 1 (e scales exactly as E * e(delta/E)).
Outputs prior_sensitivity.json and .log.
"""
from _paths import RESDIR, SCRIPTS, DATA
import sys, json, time, numpy as np
import twochannel as bc
from scipy.optimize import brentq
t0 = time.time()
b1, w0 = bc.B1[1.0], bc.W0[1.0]
DEPTHS = [5.0, 10.0, b1, 20.0, 30.0]
DELTAS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
PRIORS = [(b_, t_) for b_ in (0.5, 1.0, 2.0) for t_ in (0.1, 1.0, 10.0)]
w = bc.wgrid(); T1 = np.ones_like(w)
out = dict(depths=DEPTHS, deltas=DELTAS, gain={}, band={}, interior={}, conv={}, unequal={}, dip={})
log = open(RESDIR + 'prior_sensitivity.log', 'w')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); log.write(s + '\n'); log.flush()

# ---------------- gain / winner table for every prior (boundary target) ----------------
for beta, tc in PRIORS:
    key = 'beta=%g,tc=%g' % (beta, tc); pw = bc.prior(w, beta, tc); rows = []
    for b in DEPTHS:
        g1, g2 = bc.G12(b, w)
        for d in DELTAS:
            ep = bc.two_channel(g1, g2, T1, pw, 1.0, d, None)[0]
            ed = bc.two_channel(g1, g2, T1, pw, 1.0, None, d)[0]
            eb, ebl = bc.two_channel(g1, g2, T1, pw, 1.0, d, d)[:2]
            rows.append(dict(b=b, d=d, par=ep, dau=ed, both=eb, both_low=ebl, gain=1 - eb / ep))
    out['gain'][key] = rows
    P(key, 'max cert gap both: %.1e' % max(r['both'] - r['both_low'] for r in rows))
    for b in DEPTHS:
        rr = [r for r in rows if r['b'] == b]
        P('  b=%6.3f gain%%: ' % b + ' '.join('%5.1f' % (100 * r['gain']) for r in rr) +
          ' | dau/par: ' + ' '.join('%.2f' % (r['dau'] / r['par']) for r in rr))

# ---------------- near-blind band for every prior ----------------
c, A, Bd = bc.cAB(1.0)
for beta, tc in PRIORS:
    key = 'beta=%g,tc=%g' % (beta, tc)
    F = (1 + (tc * w0) ** 2) ** (-beta / 2); rows = []
    for d in DELTAS:
        eref = float(np.median([bc.edau_local(b1 + s * x, d, beta, tc) for x in (2.0, 2.25, 2.5, 2.75, 3.0) for s in (-1, 1)]))
        lev = eref + 0.5 * (F - eref); contrast = (F - eref) / F
        pred = 2 * d / (c * lev)
        f = lambda x: bc.edau_local(b1 + x, d, beta, tc) - lev
        try:
            xr = brentq(f, 1e-3 * pred, 2.9, xtol=1e-6 * pred); xl = brentq(f, -2.9, -1e-3 * pred, xtol=1e-6 * pred); wd = xr - xl
        except ValueError:
            wd = float('nan')
        rows.append(dict(d=d, F=F, eref=eref, contrast=contrast, level=lev, width=wd, pred=pred, edau_b1=bc.edau_local(b1, d, beta, tc)))
    out['band'][key] = rows
    P(key, 'F=%.4f' % F, ' contrast%%: ' + ' '.join('%.1f' % (100 * r['contrast']) for r in rows),
      '| width cm: ' + ' '.join('%.3g' % r['width'] for r in rows), '| ratio: ' + ' '.join('%.3f' % (r['width'] / r['pred']) for r in rows))

# ---------------- interior target T = Gamma_1(x0 = b/2), base prior ----------------
pw = bc.prior(w, 1.0, 1.0)
for b in DEPTHS:
    g1, g2 = bc.G12(b, w); T = bc.G12(b / 2, w)[0]; rr = []
    for d in DELTAS:
        ep = bc.two_channel(g1, g2, T, pw, 1.0, d, None)[0]; ed = bc.two_channel(g1, g2, T, pw, 1.0, None, d)[0]
        eb, ebl = bc.two_channel(g1, g2, T, pw, 1.0, d, d)[:2]
        rr.append(dict(d=d, par=ep, dau=ed, both=eb, both_low=ebl, gain=1 - eb / ep))
    out['interior'][str(b)] = rr
    P('interior x0=b/2, b=%6.3f gain%%: ' % b + ' '.join('%5.1f' % (100 * r['gain']) for r in rr) + ' | dau/par: ' + ' '.join('%.2f' % (r['dau'] / r['par']) for r in rr))

# ---------------- delta/E  <->  relative data noise for a typical input (sin^2, 24 h) ----------------
fh = bc.pulse_hat(w); nf = bc.l2w(np.sqrt(pw) * fh, w)
for b in DEPTHS:
    g1, g2 = bc.G12(b, w)
    r1 = bc.l2w(g1 * fh, w) / nf; r2 = bc.l2w(g2 * fh, w) / nf
    out['conv'][str(b)] = dict(r1=r1, r2=r2)
    P('typical input: b=%6.3f  ||G1 f||/||f||_beta = %.4f, ||G2 f||/||f||_beta = %.4f  (relative noise eta_i = (delta/E)/r_i)' % (b, r1, r2))

# ---------------- unequal noise: equal RELATIVE noise per channel ----------------
for b in DEPTHS:
    g1, g2 = bc.G12(b, w); r1, r2 = out['conv'][str(b)]['r1'], out['conv'][str(b)]['r2']; rr = []
    for eta in [5e-2, 1e-2, 1e-3, 1e-4, 1e-6]:
        d1, d2 = eta * r1, eta * r2
        ep = bc.two_channel(g1, g2, T1, pw, 1.0, d1, None)[0]; ed = bc.two_channel(g1, g2, T1, pw, 1.0, None, d2)[0]
        eb = bc.two_channel(g1, g2, T1, pw, 1.0, d1, d2)[0]
        ed_eq = bc.two_channel(g1, g2, T1, pw, 1.0, None, d1)[0]; eb_eq = bc.two_channel(g1, g2, T1, pw, 1.0, d1, d1)[0]
        rr.append(dict(eta=eta, d1=d1, d2=d2, par=ep, dau=ed, both=eb, gain=1 - eb / ep, dau_eqabs=ed_eq, gain_eqabs=1 - eb_eq / ep))
    out['unequal'][str(b)] = rr
    P('equal relative noise, b=%6.3f: ' % b + ' '.join('eta=%.0e: gain %.1f%% (eq.abs %.1f%%), dau/par %.2f (eq.abs %.2f);' %
      (r['eta'], 100 * r['gain'], 100 * r['gain_eqabs'], r['dau'] / r['par'], r['dau_eqabs'] / r['par']) for r in rr))

# ---------------- data-level dip under periodic forcing at omega_0 ----------------
bs = np.linspace(b1, 2 * b1, 4001); amp = np.abs(np.array([bc.G12(bb, np.array([w0]))[1][0] for bb in bs]))
amax = amp.max()
for eta in [5e-2, 1e-2, 1e-3]:
    hw = eta * amax / abs(A)
    out['dip'][str(eta)] = dict(halfwidth_cm=hw, amax=amax, A=abs(A))
    P('periodic forcing at omega0 (period %.1f h): daughter amplitude < eta * (max over [b1,b2]) for |b-b1| < %.3g cm (eta=%.0e)' % (2 * np.pi / w0, hw, eta))
json.dump(out, open(RESDIR + 'prior_sensitivity.json', 'w'), indent=1)
P('time %.0f s' % (time.time() - t0))
