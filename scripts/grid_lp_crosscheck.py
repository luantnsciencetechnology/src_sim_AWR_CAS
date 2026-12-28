# Optimal-recovery theorem (exact LP duality on a grid) and rate theorem (rates, blind-depth floor).
# Independent LP implementation with a dual certificate; uses scipy's HiGHS (cross-check only).
# Primal (measure LP on a grid):  max sum |T_k|^2 h_k  s.t. sum w0_k h_k <= E^2, sum |G_ik|^2 h_k <= d_i^2, h>=0
# Dual: min l0 E^2 + sum l_i d_i^2 s.t. l0 w0_k + sum l_i |G_ik|^2 >= |T_k|^2  (k in grid), l>=0
# Certified sandwich: grid-primal value <= e^2 <= (dual value) * max_{fine grid} |T|^2/Lambda   (Lambda from grid dual)
from _paths import RESDIR, SCRIPTS, DATA
import numpy as np, mpmath as mp, sys, json
from scipy.optimize import linprog
from mpsymbol import *
mp.mp.dps = 30

def tables(L1, L2, a, b, nu, ws, x_int=None, tau=1):
    """log|Gamma_i(b,w)| (i=1..m) and log|Gamma_j(x_int,w)| (all j) on grid ws (float array)"""
    lg, lt = [], []
    for w in ws:
        xs = [b] + ([x_int] if x_int is not None else [])
        G = symbol(w, nu, L1, L2, a, xs, tau)
        lg.append([float(mp.log(abs(g))) for g in G[0]])
        if x_int is not None: lt.append([float(mp.log(abs(g))) for g in G[1]])
    return np.array(lg), (np.array(lt) if x_int is not None else None)

def lp(logT2, logw0, logG2, E, deltas, cap=1e10):
    """Primal on grid with columns dropped where some data coefficient > cap or objective < 1e-14*max
    (dropping columns can only DECREASE the primal => valid lower bound for e^2);
    dual on grid with data coefficients capped at cap (capping can only make the dual HARDER to satisfy
    => valid upper bound on the grid, made rigorous on the fine grid by certify())."""
    K, n = logG2.shape
    obj = np.exp(logT2 - logw0) * E**2
    osc = obj.max(); obj = obj/osc
    A = np.array([np.ones(K)] + [np.exp(np.minimum(logG2[:, i] - logw0 - 2*np.log(deltas[i]), 700)) * E**2 for i in range(n)])
    # column scaling by the objective: variable g_k = obj_k h_k / P (objective = P sum g_k), P = current value estimate;
    # iterate so that the dropped columns (possible contribution < 1e-10 P each) are negligible RELATIVE to the optimum
    P = 1.0; keepd = obj >= 1e-14*0  # keep all columns with positive objective
    keepd = obj > 0
    for it in range(4):
        B = A * P / np.maximum(obj, 1e-300)
        keep = keepd & (B.max(axis=0) <= cap)
        Bz = np.where(B < 1e-9, 0.0, B)
        res = linprog(-np.ones(keep.sum()), A_ub=Bz[:, keep], b_ub=np.ones(n+1), bounds=(0, None), method='highs')
        assert res.status == 0, res.message
        viol = max(1.0, (B[:, keep] @ res.x).max()); res.x = res.x/viol
        Pn = res.x.sum()*P
        if abs(Pn/P - 1) < 1e-6: P = Pn; break
        P = Pn
    primal = P*osc
    Bc = np.minimum(Bz, cap)[:, keepd]
    resd = linprog(np.ones(n+1), A_ub=-Bc.T, b_ub=-np.ones(keepd.sum()), bounds=(0, None), method='highs')
    assert resd.status == 0, resd.message
    mu = resd.x*osc*P
    h = np.zeros(K); h[keep] = res.x*P/obj[keep]
    return primal, mu, resd.fun*osc*P, h

def single_channel(logT2, logw0, logG2, E, delta):
    """exact value of the grid LP with ONE data channel: e^2 = E^2 * (upper concave nondecreasing envelope of
    the points (x_k, y_k) = (|G_k|^2/w0_k, |T_k|^2/w0_k) evaluated at t = delta^2/E^2)  (two-atom formula)"""
    x = np.exp(logG2 - logw0); y = np.exp(logT2 - logw0); t = delta**2/E**2
    best = y[x <= t].max() if np.any(x <= t) else 0.0
    lo = np.where(x <= t)[0]; hi = np.where(x > t)[0]
    for k in lo:
        th = (t - x[k])/(x[hi] - x[k])            # weight of the right point
        best = max(best, np.max(y[k] + th*(y[hi] - y[k])))
    return E**2*best

def certify(mu, logT2f, logw0f, logG2f, E, deltas):
    """upper bound: scale dual so it is feasible on the fine grid; returns (scaled value, scale factor)"""
    n = logG2f.shape[1]
    Lam = mu[0]/E**2*np.exp(logw0f) + sum(mu[i+1]/deltas[i]**2*np.exp(logG2f[:, i]) for i in range(n))
    ratio = np.exp(logT2f) / Lam
    s = max(1.0, ratio.max())
    return s*mu.sum(), s

out = {}
print("=== (1) one layer, diffusive test set: D=v=5, R=(2,1), kappa=(0.1,0.5), nu=0.8, beta=1, E=1, T=1 (boundary target) ===")
L = Layer(D=5, v=5, phi=1, R=[2, 1], kap=[0.1, 0.5], y=[1.0]); nu = 0.8; beta = 1.0; E = 1.0
mp.mp.dps = 40
_lam = lambda w: lam_of(w, nu)
_f = lambda w: mp.re(L.mum(L.p(_lam(w))[0]) - L.mum(L.p(_lam(w))[1]))
w0m = mp.findroot(_f, 0.6698); bblind = 2*mp.pi/abs(mp.im(L.mum(L.p(_lam(w0m))[0]) - L.mum(L.p(_lam(w0m))[1])))
print("  exact w0 = %s, b1 = %s" % (mp.nstr(w0m, 15), mp.nstr(bblind, 15)))
w0b = float(w0m); mp.mp.dps = 30
near = np.concatenate([w0b + s*np.logspace(-13, -1.5, 120) for s in (-1, 1)] + [[w0b]])
ws = np.unique(np.concatenate([[0.0], np.logspace(-4, 4, 1500), near]))
wf = np.unique(np.concatenate([ws, np.logspace(-4, 4, 6000), w0b + np.linspace(-0.03, 0.03, 3001), near*(1+1e-14)]))
for b in [40.0, 58.0, float(bblind), 70.0]:
    lg, _ = tables(L, L, 1.0, b, nu, ws); lgf, _ = tables(L, L, 1.0, b, nu, wf)
    logw0 = beta*np.log1p(ws**2); logw0f = beta*np.log1p(wf**2)
    for d in [1e-3, 1e-5, 1e-7, 1e-9]:
        row = {}
        for chans in [(0,), (1,), (0, 1)]:
            dl = [d]*len(chans)
            pv, mu, dv, h = lp(np.zeros(len(ws)), logw0, 2*lg[:, chans], E, dl)
            ub, sc = certify(mu, np.zeros(len(wf)), logw0f, 2*lgf[:, chans], E, dl)
            nat = np.sum(h > 1e-9*h.max())
            row[chans] = (np.sqrt(pv), np.sqrt(dv), np.sqrt(ub), mu/np.array([E**2]+dl)**1, nat)
        e1, e2, e12 = row[(0,)][0], row[(1,)][0], row[(0, 1)][0]
        print(" b=%6.3f d=%.0e: e_par=%.4f e_dau=%.4f e_both=%.4f [certified upper %.4f, gap primal/dual %.1e, #atoms %d]; gain(both vs best single)=%.1f%%; multipliers(both) l0=%.3g l_par=%.3g l_dau=%.3g"
              % (b, d, e1, e2, e12, row[(0, 1)][2], abs(row[(0, 1)][0]-row[(0, 1)][1]), row[(0, 1)][4], 100*(1-e12/min(e1, e2)),
                 row[(0, 1)][3][0], row[(0, 1)][3][1], row[(0, 1)][3][2]))
        out["b=%g d=%g" % (b, d)] = [float(e1), float(e2), float(e12)]
print("  blind-depth floor E(1+w0^2)^(-1/2) =", (1+w0b**2)**-0.5)

print("=== (2) rates, two layers (diffusion-dominated synthetic set); beta=1, E=1, T=1 ===")
L1 = Layer(D=2.0, v=0.5, phi=0.4, R=[3, 1.2], kap=[0.05, 0.3], y=[1.0])
L2 = Layer(D=4.0, v=0.5*0.4/0.3, phi=0.3, R=[2, 1], kap=[0.01, 0.1], y=[1.0])
a, b = 4.0, 8.0
th1 = a*np.sqrt(3/2) + (b-a)*np.sqrt(2/4); th2 = min(a*np.sqrt(1.2/2), a*np.sqrt(3/2)) + (b-a)*np.sqrt(1/4)
for nu in [1.0, 0.8]:
    k1 = np.cos(nu*np.pi/4)
    ws = np.unique(np.concatenate([[0.0], np.logspace(-5, 5, 3000)]))
    lg, _ = tables(L1, L2, a, b, nu, ws); logw0 = beta*np.log1p(ws**2)
    print(" nu=%.1f a=%g b=%g: theta*_1=%.4f theta*_2=%.4f; asymptotic e1/e2 = (th1/th2)^(2beta/nu) = %.3f" % (nu, a, b, th1, th2, (th1/th2)**(2*beta/nu)))
    for d in [1e-2, 1e-4, 1e-8, 1e-12, 1e-16, 1e-20, 1e-30]:
        es = []
        for chans in [(0,), (1,)]:
            pv, mu, dv, h = lp(np.zeros(len(ws)), logw0, 2*lg[:, chans], E, [d]); es.append(np.sqrt(pv))
        asy1 = E*(k1*th1/np.log(E/d))**(2*beta/nu); asy2 = E*(k1*th2/np.log(E/d))**(2*beta/nu)
        print("   d=%.0e: e1=%.4g (e1/asy1=%.3f)  e2=%.4g (e2/asy2=%.3f)  e1/e2=%.3f" % (d, es[0], es[0]/asy1, es[1], es[1]/asy2, es[0]/es[1]))
print("=== (3) interior target T = Gamma_j(x0) (rate theorem(ii)-(iii)), one layer, diffusive test set, nu=0.8, b=50 (exact 2-atom formula) ===")
L = Layer(D=5, v=5, phi=1, R=[2, 1], kap=[0.1, 0.5], y=[1.0]); nu = 0.8
ws = np.unique(np.concatenate([[0.0], np.logspace(-4, 5, 4000)]))
for x0, j in [(25.0, 0), (40.0, 0)]:
    lg, lt = tables(L, L, 1.0, 50.0, nu, ws, x_int=x0)
    r1, r2 = np.sqrt(2/5), np.sqrt(1/5)
    thT = x0*(r1 if j == 0 else r2)
    print(" target component %d at x0=%g: theta_T=%.3f; zeta_par=%.3f zeta_dau=%.3f" % (j+1, x0, thT, min(1, thT/(50*r1)), min(1, thT/(50*r2))))
    prev = None
    for d in [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14, 1e-16, 1e-20, 1e-24]:
        es = {chans: np.sqrt(single_channel(2*lt[:, j], np.log1p(ws**2), 2*lg[:, chans[0]], 1.0, d)) for chans in [(0,), (1,)]}
        line = "   d=%.0e: e_par=%.4g e_dau=%.4g  e_par/e_dau=%.3f  e_dau/d=%.4g" % (d, es[(0,)], es[(1,)], es[(0,)]/es[(1,)], es[(1,)]/d)
        if prev is not None:
            line += "  | local exponents par %.3f dau %.3f" % (np.log(prev[1][(0,)]/es[(0,)])/np.log(prev[0]/d), np.log(prev[1][(1,)]/es[(1,)])/np.log(prev[0]/d))
        print(line); prev = (d, es)
    if x0 == 25.0:
        pv, mu, dv, h = lp(2*lt[:, j], np.log1p(ws**2), 2*lg[:, [1]], 1.0, [1e-6])
        print("   cross-check LP vs 2-atom formula at d=1e-6 (daughter): %.6g vs %.6g" % (np.sqrt(pv), np.sqrt(single_channel(2*lt[:, j], np.log1p(ws**2), 2*lg[:, 1], 1.0, 1e-6))))
print("=== (4) Lipschitz constant for the set D=v=5, R=(3,1.5), k=(0.0116,0.0139), y=0.5, nu=0.8, b=50, x0=25 ===")
L = Layer(D=5, v=5, phi=1, R=[3, 1.5], kap=[3*0.0116, 1.5*0.0139], y=[0.5]); nu = 0.8
ws = np.unique(np.concatenate([[0.0], np.logspace(-5, 4, 3000)]))
lg, lt = tables(L, L, 1.0, 50.0, nu, ws, x_int=25.0)
for d in [1e-2, 1e-4, 1e-6]:
    e = [np.sqrt(single_channel(2*lt[:, 0], np.log1p(ws**2), 2*lg[:, chans], 1.0, d)) for chans in [0, 1]]
    print("   d=%.0e: e_par/e_dau = %.3f" % (d, e[0]/e[1]))
json.dump(out, open(RESDIR + 'grid_lp_crosscheck.json', 'w'), indent=1)
