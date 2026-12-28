"""Blind depths of the daughter channel with a ROBIN (flux, third-type) inlet, as in
van Genuchten (1985) Eqs. (10)-(11): v c_i - D dc_i/dx = v f(t) delta_{i1} at x = 0.
Model: one homogeneous column (nitrification NH4+ -> NO2-, vG 1985 Example 1: v = 1 cm/h, D = 0.18 cm^2/h,
R = (2,1), kappa = (0.01, 0.1) 1/h, y = 1), nu = 1 and nu = 0.8 (tau = 1 h, our assumption).

Closed forms:
  Dirichlet: Gamma(b) = exp(b mu^-(P)) e1;            Robin: Gamma^R(b) = h(P) e1,
  h(z) = exp(b mu^-(z)) g(z),  g(z) = 2v/(v + sqrt(v^2 + 4Dz))  (= v/(v - D mu^-(z))).
  Gamma_2^R = 0  <=>  exp(b Dmu) = g(p2)/g(p1),  Dmu = mu^-(p1) - mu^-(p2).
  Real b > 0 solves b Dmu = L + 2 pi i n, L = Log(g(p2)/g(p1)).
Checks: (i) Robin closed form vs independent brute force (2m first-order system with the Robin row);
        (ii) |Gamma_2^R| at the computed (b_n, w_n); (iii) predicted asymptotic shift
        b_n^R - b_n^D -> [theta0 - l0 B'(w0)/A'(w0)] / B0  (A + iB = Dmu, l + i theta = L at w0).
Usage: python robin_inlet.py   (about 1 min)
"""
from _paths import RESDIR, SCRIPTS, DATA
import mpmath as mp, json, sys
mp.mp.dps = 40
D, v, R, kap, y = mp.mpf('0.18'), mp.mpf(1), [mp.mpf(2), mp.mpf(1)], [mp.mpf('0.01'), mp.mpf('0.1')], mp.mpf(1)
q = y * kap[0]

def lam(w, nu):
    return (mp.mpc(0, w)) ** nu if w != 0 else mp.mpc(0)
def p_of(w, nu):
    s = lam(w, nu); return [R[0] * s + kap[0], R[1] * s + kap[1]]
mum = lambda z: (v - mp.sqrt(v**2 + 4 * D * z)) / (2 * D)
g = lambda z: 2 * v / (v + mp.sqrt(v**2 + 4 * D * z))
def gamma(b, w, nu, robin):
    p1, p2 = p_of(w, nu)
    h = (lambda z: mp.exp(b * mum(z)) * g(z)) if robin else (lambda z: mp.exp(b * mum(z)))
    return h(p1), q * (h(p1) - h(p2)) / (p2 - p1)      # Gamma_2 = -q h[p1,p2]

def brute(b, w, nu, robin):
    """independent: Y' = A Y, Y = (c, c'); inlet row (Robin: v c - D c' = v e1; Dirichlet: c = e1);
    bounded solution = combination of eigenvectors with Re(eig) < 0."""
    p1, p2 = p_of(w, nu)
    P = mp.matrix([[p1, 0], [-q, p2]])
    A = mp.zeros(4, 4)
    for i in range(2):
        A[i, 2 + i] = 1; A[2 + i, 2 + i] = v / D
        for j in range(2): A[2 + i, j] = P[i, j] / D
    E, V = mp.eig(A)
    idx = [k for k in range(4) if mp.re(E[k]) < 0]
    M = mp.zeros(2, 2); rhs = mp.matrix([1, 0]) * (v if robin else 1)
    for r in range(2):
        for c, k in enumerate(idx):
            M[r, c] = (v * V[r, k] - D * V[2 + r, k]) if robin else V[r, k]
    al = mp.lu_solve(M, rhs)
    return [sum(V[r, k] * mp.exp(E[k] * b) * al[c] for c, k in enumerate(idx)) for r in range(2)]

out = {}
for nu in [1.0, 0.8]:
    nu = mp.mpf(nu)
    dmu = lambda w: mum(p_of(w, nu)[0]) - mum(p_of(w, nu)[1])
    w0 = mp.findroot(lambda w: mp.re(dmu(w)), 0.43 if nu == 1 else 0.15)
    d0 = dmu(w0); B0 = mp.im(d0)
    Lf = lambda w: mp.log(g(p_of(w, nu)[1]) / g(p_of(w, nu)[0]))
    # check closed form vs brute (Robin and Dirichlet) at a few (b, w)
    err = 0
    for (bb, ww) in [(10, 0.05), (15.4, 0.43), (40, 1.3), (25, 0)]:
        for rob in (False, True):
            G = gamma(bb, ww, nu, rob); Bv = brute(bb, ww, nu, rob)
            err = max(err, max(abs(G[i] - Bv[i]) / abs(Bv[i]) for i in range(2)))
    # blind depths: for n with sign(n) = sign(B0), solve Im[(L + 2 pi i n)/Dmu] = 0 near w0
    rows = []
    sgn = 1 if B0 > 0 else -1
    for n in list(range(0, 9)) + [20, 50]:
        nn = sgn * n
        F = lambda w: mp.im((Lf(w) + 2j * mp.pi * nn) / dmu(w))
        try:
            if n == 0:   # scan for n = 0 solutions
                grid = [mp.mpf(10) ** (k / 50) for k in range(-200, 101)]
                vals = [F(x) for x in grid]; sols = []
                for k in range(len(grid) - 1):
                    if vals[k] * vals[k + 1] < 0:
                        r = mp.findroot(F, (grid[k], grid[k + 1]), solver='bisect' if False else 'illinois')
                        bR = mp.re((Lf(r) + 2j * mp.pi * nn) / dmu(r))
                        if bR > 0: sols.append((r, bR))
                for (r, bR) in sols:
                    rows.append(dict(n=0, w=float(r), bR=float(bR), bD=None, absG2=float(abs(gamma(bR, r, nu, True)[1])),
                                     relG2=float(abs(gamma(bR, r, nu, True)[1]) / abs(gamma(bR * mp.mpf('0.97'), r, nu, True)[1]))))
                if not sols: rows.append(dict(n=0, note='no n=0 root with b>0 on w in [1e-4,1e2]'))
                continue
            r = mp.findroot(F, w0)
            bR = mp.re((Lf(r) + 2j * mp.pi * nn) / dmu(r)); bD = 2 * mp.pi * n / abs(B0)
            G2 = gamma(bR, r, nu, True)[1]; G2n = gamma(bR * mp.mpf('0.97'), r, nu, True)[1]
            Gb = brute(bR, r, nu, True)[1]
            rows.append(dict(n=n, w=float(r), bR=float(bR), bD=float(bD), shift=float(bR - bD),
                             relG2=float(abs(G2) / abs(G2n)), brute_relG2=float(abs(Gb) / abs(G2n))))
        except Exception as e:
            rows.append(dict(n=n, error=str(e)[:80]))
    # predicted asymptotic shift
    hstep = mp.mpf('1e-12')
    Ap = (mp.re(dmu(w0 + hstep)) - mp.re(dmu(w0 - hstep))) / (2 * hstep)
    Bp = (mp.im(dmu(w0 + hstep)) - mp.im(dmu(w0 - hstep))) / (2 * hstep)
    L0 = Lf(w0)
    pred = (mp.im(L0) - mp.re(L0) * Bp / Ap) / B0
    # b_n = (theta + 2 pi n)/B(w_n) + O(1/n), sign(n) = sign(B0): shift needs no extra sign
    out[str(float(nu))] = dict(w0=float(w0), bD1=float(2 * mp.pi / abs(B0)), closed_vs_brute=float(err), rows=rows,
                               predicted_shift=float(pred), L0=[float(mp.re(L0)), float(mp.im(L0))])
    print("nu=%s: w0=%s, Dirichlet b1=%s, max rel(closed vs brute)=%s, predicted asymptotic shift b^R-b^D=%s cm" % (
        nu, mp.nstr(w0, 8), mp.nstr(2 * mp.pi / abs(B0), 8), mp.nstr(err, 3), mp.nstr(pred, 6)))
    for r in rows: print("   ", r)
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else RESDIR + 'robin_inlet.json', 'w'), indent=1)
