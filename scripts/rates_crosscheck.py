# Second implementation (mpmath symbol and grid LP, scipy/HiGHS) of the key rate and blind-depth numbers; cross-check only.
from _paths import RESDIR, SCRIPTS, DATA
import numpy as np, mpmath as mp, sys
from mpsymbol import *
src = open(SCRIPTS + 'grid_lp_crosscheck.py').read().split('out = {}')[0]
exec(src)          # tables, lp, single_channel, certify
mp.mp.dps = 30
VG = lambda: Layer(D=0.18, v=1.0, phi=1.0, R=[2, 1], kap=[0.01, 0.1], y=[1.0])

RUN_AB = len(sys.argv) < 2
if RUN_AB: print("=== (A) gains at the vG-Cho blind depth, nu=1, beta=1, E=1, T=1 (certified LP) ===")
L = VG(); nu = 1.0
mp.mp.dps = 40
f = lambda w: mp.re(L.mum(L.p(lam_of(w, nu))[0]) - L.mum(L.p(lam_of(w, nu))[1]))
w0 = mp.findroot(f, 0.427); b1 = 2*mp.pi/abs(mp.im(L.mum(L.p(lam_of(w0, nu))[0]) - L.mum(L.p(lam_of(w0, nu))[1])))
print("  w0 = %s, b1 = %s, floor = %s" % (mp.nstr(w0, 10), mp.nstr(b1, 10), mp.nstr((1+w0**2)**-0.5, 6)))
mp.mp.dps = 30; w0f = float(w0)
near = np.concatenate([w0f + s*np.logspace(-13, -1.5, 120) for s in (-1, 1)] + [[w0f]])
ws = np.unique(np.concatenate([[0.0], np.logspace(-5, 3.5, 1500), near]))
wf = np.unique(np.concatenate([ws, np.logspace(-5, 3.5, 6000), w0f + np.linspace(-0.03, 0.03, 3001), near*(1+1e-14)]))
lg, _ = tables(L, L, 1.0, float(b1), nu, ws); lgf, _ = tables(L, L, 1.0, float(b1), nu, wf)
lw, lwf = np.log1p(ws**2), np.log1p(wf**2)
for d in [1e-3, 1e-5, 1e-7, 1e-9]:
    r = {}
    for chans in [(0,), (1,), (0, 1)]:
        pv, mu, dv, h = lp(np.zeros(len(ws)), lw, 2*lg[:, chans], 1.0, [d]*len(chans))
        ub, _ = certify(mu, np.zeros(len(wf)), lwf, 2*lgf[:, chans], 1.0, [d]*len(chans))
        r[chans] = (np.sqrt(pv), np.sqrt(ub))
    best = min(r[(0,)][0], r[(1,)][0])
    print("  d=%.0e: e_par=%.4f e_dau=%.4f e_both=%.4f [%.4f,%.4f]  gain=%.1f%%" % (d, r[(0,)][0], r[(1,)][0], r[(0, 1)][0], r[(0, 1)][0], r[(0, 1)][1], 100*(1-r[(0, 1)][0]/best)))

print("=== (B) interior target T = c1(x0=b/2), nitrification nu=1, one layer, b=17.8, beta=1 (certified LP) ===")
b = 17.8; x0 = b/2
ws = np.unique(np.concatenate([[0.0], np.logspace(-5, 3, 2500)]))
wf = np.unique(np.concatenate([ws, np.logspace(-5, 3, 8000)]))
lg, lt = tables(L, L, 1.0, b, nu, ws, x_int=x0); lgf, ltf = tables(L, L, 1.0, b, nu, wf, x_int=x0)
lw, lwf = np.log1p(ws**2), np.log1p(wf**2)
for d in [1e-4, 1e-5, 1e-6, 1e-7]:
    r = {}
    for chans in [(0,), (1,), (0, 1)]:
        pv, mu, dv, h = lp(2*lt[:, 0], lw, 2*lg[:, chans], 1.0, [d]*len(chans))
        ub, _ = certify(mu, 2*ltf[:, 0], lwf, 2*lgf[:, chans], 1.0, [d]*len(chans))
        r[chans] = (np.sqrt(pv), np.sqrt(ub), mu)
    best = min(r[(0,)][0], r[(1,)][0])
    print("  d=%.0e: e_par=%.3e e_dau=%.3e e_both=%.3e [ub %.3e]  best/both = %.2f ; multipliers(both) = %s" % (
        d, r[(0,)][0], r[(1,)][0], r[(0, 1)][0], r[(0, 1)][1], best/r[(0, 1)][0], np.array2string(r[(0, 1)][2], precision=3)))
for bb in [8.0, 30.0, 45.0]:
    lg, lt = tables(L, L, 1.0, bb, nu, ws, x_int=bb/2)
    d = 1e-6; es = []
    for chans in [(0,), (1,), (0, 1)]:
        es.append(np.sqrt(lp(2*lt[:, 0], lw, 2*lg[:, chans], 1.0, [d]*len(chans))[0]))
    print("  b=%g x0=b/2 d=1e-6: e_par=%.3e e_dau=%.3e e_both=%.3e best/both=%.2f" % (bb, es[0], es[1], es[2], min(es[:2])/es[2]))

print("=== (C) two-layer blind depths (illustrative sets) ===")
exec(open(SCRIPTS + 'blind_depths.py').read().split('def two_layer_parts')[0].split('print("=== blind-depth lemma(ii)')[0])
s2 = open(SCRIPTS + 'blind_depths.py').read()
L1 = L2 = VG(); a = 10.0
exec('def two_layer_parts' + s2.split('def two_layer_parts')[1].split('for nu in [1.0, 0.8]:')[0])
for nu in [1.0, 0.8]:
    T1 = Layer(D=0.18, v=1.0, phi=1.0, R=[3, 1], kap=[0.03, 0.2], y=[1.0]); T2 = VG()
    res = sorted(blind_two(nu, nmax=6, L1=T1, L2=T2, a=10.0, wlo=-3, whi=1, N=500), key=lambda t: t[2])
    print("  topsoil(R=(3,1),kap=(0.03,0.2)) over vG, a=10, nu=%.1f: b_n =" % nu, [mp.nstr(t[2], 6) for t in res][:6],
          " w_n =", [mp.nstr(t[1], 5) for t in res][:6], " max rel|G2| =", mp.nstr(max(t[3] for t in res), 2))
A1 = Layer(D=0.18, v=1.0, phi=1.0, R=[2, 1], kap=[0.01, 0.1], y=[1.0]); A2 = Layer(D=0.18, v=1.0, phi=1.0, R=[2, 1], kap=[0.1, 0.01], y=[1.0])
res = sorted(blind_two(1.0, nmax=8, L1=A1, L2=A2, a=10.0, wlo=-3, whi=1.5, N=900), key=lambda t: t[2])
print("  layer1 vG (sign cond. holds) over layer2 with swapped kappa (fails), a=10, nu=1:",
      [(n, mp.nstr(w, 6), mp.nstr(bb, 7), mp.nstr(rel, 2)) for (n, w, bb, rel, _) in res])
