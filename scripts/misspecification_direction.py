# Second implementation of the misspecification-theorem numbers: vG nitrification, nu=0.8, one layer, b=20, T=1, beta=1, E=1.
# Method alpha~ = optimal (optimal-recovery theorem) for misspecified theta~, applied to data from the true theta; exact worst case of a
# multiplier method: e~^2 = min{l0 E^2 + l1 d^2 : |M|^2/(l0 w) + |N|^2/l1 <= 1}, M = 1 - alpha~ G, N = alpha~, w=(1+om^2)^beta.
from _paths import RESDIR, SCRIPTS, DATA
import numpy as np, mpmath as mp, sys
from scipy.optimize import minimize_scalar
from mpsymbol import *
mp.mp.dps = 30
nu, b, E, beta = 0.8, 20.0, 1.0, 1.0
def G1(L, ws):
    return np.array([complex(symbol(w, nu, L, L, 1.0, [b])[0][0]) for w in ws])
def dual_single(G, w, d):
    """supporting line of the upper concave envelope of (x,y)=(|G|^2/w, 1/w) at t=d^2/E^2 -> (l0, l)"""
    x = np.abs(G)**2/w; y = 1/w; t = d**2/E**2
    lo = np.where(x <= t)[0]; hi = np.where(x > t)[0]
    best, pair = y[lo].max(), (lo[np.argmax(y[lo])], None)
    for k in lo:
        th = (t - x[k])/(x[hi] - x[k]); val = y[k] + th*(y[hi]-y[k]); j = np.argmax(val)
        if val[j] > best: best, pair = val[j], (k, hi[j])
    k, l = pair
    if l is None: return y[k], 0.0, best
    lam = (y[l]-y[k])/(x[l]-x[k]); l0 = y[k] - lam*x[k]
    viol = np.max(y - l0 - lam*x)            # feasibility on grid (should be <= ~0)
    return l0 + max(viol, 0), lam, best
def worst(M2, N2, w, d):
    n2 = N2.max()
    if n2 == 0: return np.sqrt(np.max(M2/w))*E
    def f(u):
        l1 = n2*(1+np.exp(u)); l0 = np.max(M2/(w*(1-N2/l1))); return l0*E**2 + l1*d**2
    us = np.linspace(-40, 40, 801); fs = [f(u) for u in us]; i = int(np.argmin(fs))
    r = minimize_scalar(f, bracket=(us[max(i-1, 0)], us[i], us[min(i+1, 800)]) if 0 < i < 800 else None, bounds=None) if 0 < i < 800 else None
    return np.sqrt(min(fs[i], r.fun if r is not None else np.inf))
for wmax in [3, 4]:
    ws = np.concatenate([[0.0], np.logspace(-5, wmax, 2500)]); w = (1+ws**2)**beta
    Lt = Layer(D=0.18, v=1.0, phi=1.0, R=[2, 1], kap=[0.01, 0.1], y=[1.0]); Gt = G1(Lt, ws)
    mods = {"kap+30%": Layer(D=0.18, v=1.0, phi=1.0, R=[2, 1], kap=[0.013, 0.1], y=[1.0]),
            "kap-30%": Layer(D=0.18, v=1.0, phi=1.0, R=[2, 1], kap=[0.007, 0.1], y=[1.0]),
            "R+30%": Layer(D=0.18, v=1.0, phi=1.0, R=[2.6, 1], kap=[0.01, 0.1], y=[1.0]),
            "R-30%": Layer(D=0.18, v=1.0, phi=1.0, R=[1.4, 1], kap=[0.01, 0.1], y=[1.0])}
    Gm = {k: G1(L, ws) for k, L in mods.items()}
    print("grid omega in [1e-5, 1e%d] (%d pts); Da = %.2f" % (wmax, len(ws), 0.01*b/1.0))
    for k in mods:
        eps = Gt/Gm[k] - 1
        print("   B_inf(%s) = %.4f" % (k, np.max(np.abs(eps)/np.sqrt(w))))
    for d in [1e-2, 1e-4, 1e-6, 1e-8]:
        l0, lam, e2 = dual_single(Gt, w, d)
        row = "  d=%.0e e_opt=%.4f" % (d, np.sqrt(e2))
        for k in mods:
            l0m, lamm, _ = dual_single(Gm[k], w, d)
            al = lamm*np.conj(Gm[k])/(l0m*w + lamm*np.abs(Gm[k])**2)
            row += "  %s: %.4f" % (k, worst(np.abs(1 - al*Gt)**2, np.abs(al)**2, w, d))
        print(row)
