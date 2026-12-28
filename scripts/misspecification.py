"""Misspecification experiments (misspecification theorem (iv)-(v)).
Quantity: exact worst-case error e~(delta) of the optimal multiplier method built for a WRONG model theta~ and
applied to data from the true theta (worst-case lemma), boundary target T = 1, beta = 1, E = 1, one channel at a time.
Cases
 (a) TWO LAYERS (numpy symbol, agrees with the mpmath symbol to 3e-15): topsoil (assumed) (R = (3,1),
     kappa = (0.03, 0.2) 1/h) over vG nitrification, a = 10 cm, b = 20 cm, nu = 1.  Perturb R_1 in layer 1 or 2,
     the daughter's R_2 in layer 2, kappa_1 (layer 1), and the interface depth a (+-10 %).  Both channels.
 (b) TEMPERED decay with a COMMON R (Langlands-type): truth P = R tau^(nu-1) (iw I - A)^nu, A = reaction
     matrix (diag -k_i, subdiag y k_1); model = additive with the same k (kappa = R k) or with kappa matched at w = 0
     (R tau^(nu-1) k^nu).  nu = 0.8, R = 2 for both species (assumed), k = (0.005, 0.1) 1/h, D, v of vG.
 (c) SPECIES-DEPENDENT nu: truth nu = (0.8, 0.9), model nu = 0.8 for both (vG nitrification otherwise).
 (d) OMITTED INTERMEDIATE: truth 1 -> 2 -> 3, model 1 -> 3 (yield product kept), channel = species 3, nu = 1:
     (d1) vG chain NH4+ -> NO2- -> NO3- (R = (2,1,1), kappa = (0.01, 0.1, 0));
     (d2) mobile intermediate R = (3, 1, 2) (assumed);  (d3) strongly sorbed intermediate R = (3, 5, 2) (assumed)  (kappa as in d1).
 (e) D +-30 % (parent channel, one layer vG, nu = 0.8, b = 20) -- completes misspecification theorem(iv) "D, nu: same mechanism".
Fastest-path exponents printed for each truth/model pair to test "a parameter on the fastest path, model slower than
truth => divergence".  Frequency grid [1e-5, 1e3] (2500 log points; 1e4 checked in (e)).
"""
from _paths import RESDIR, SCRIPTS, DATA
import numpy as np, json, sys
from onelayer import gamma, method_alpha, worst_case, lam, mum
from chainsideways.model import Params
from chainsideways.symbol_np import gamma2
E, beta = 1.0, 1.0
deltas = [1e-2, 1e-4, 1e-6, 1e-8]
W = np.concatenate([[0.0], np.logspace(-5, 3, 2500)]); W0 = (1 + W ** 2) ** beta
res = {}

def run(name, Gt, Gm, note=""):
    """Gt, Gm: true / model symbol of ONE channel on W."""
    row = []
    for d in deltas:
        eo = worst_case(np.abs(1 - method_alpha(Gt, 1.0, W0, E, d) * Gt) ** 2, np.abs(method_alpha(Gt, 1.0, W0, E, d)) ** 2, W0, E, d)
        a = method_alpha(Gm, 1.0, W0, E, d)
        et = worst_case(np.abs(1 - a * Gt) ** 2, np.abs(a) ** 2, W0, E, d)
        row.append((eo, et))
    with np.errstate(all='ignore'):
        r = np.abs(Gt / Gm); eps = np.abs(Gt / Gm - 1) / np.sqrt(W0)
    Binf = float(np.nanmax(np.where(np.isfinite(eps), eps, np.nan)))
    res[name] = dict(e_opt=[x[0] for x in row], e_tilde=[x[1] for x in row], B_inf=Binf,
                     ratio_hf=float(r[-1]) if np.isfinite(r[-1]) else None, note=note)
    print("%-58s e_opt=%s  e~=%s  B_inf=%.3g %s" % (name, np.round([x[0] for x in row], 3), np.round([x[1] for x in row], 3), Binf, note))
    sys.stdout.flush()

# (a) two layers ---------------------------------------------------------------------------------------------
def P2(**kw):
    base = dict(a=10.0, D=[0.18, 0.18], v=[1.0, 1.0], phi=[1.0, 1.0], R=[[3.0, 1.0], [2.0, 1.0]], kap=[[0.03, 0.2], [0.01, 0.1]],
                y=[1.0], nu=1.0, tau=1.0)
    base.update(kw); return Params(**base)
b = 20.0
th = lambda p, i: (min([p.a * np.sqrt(p.R[0][s1] / p.D[0]) + (b - p.a) * np.sqrt(p.R[1][s2] / p.D[1])
                        for s1 in range(i + 1) for s2 in range(s1, i + 1)]))
pt = P2(); g_true = gamma2(b, W, pt)
print("(a) two layers: theta*_1 = %.3f, theta*_2 = %.3f (true)" % (th(pt, 0), th(pt, 1)))
cases = [("R1(layer1)+30%", dict(R=[[3.9, 1.0], [2.0, 1.0]])), ("R1(layer1)-30%", dict(R=[[2.1, 1.0], [2.0, 1.0]])),
         ("R1(layer2)+30%", dict(R=[[3.0, 1.0], [2.6, 1.0]])), ("R1(layer2)-30%", dict(R=[[3.0, 1.0], [1.4, 1.0]])),
         ("R2(layer2)+30%", dict(R=[[3.0, 1.0], [2.0, 1.3]])), ("R2(layer2)-30%", dict(R=[[3.0, 1.0], [2.0, 0.7]])),
         ("kappa1(layer1)+30%", dict(kap=[[0.039, 0.2], [0.01, 0.1]])), ("kappa1(layer1)-30%", dict(kap=[[0.021, 0.2], [0.01, 0.1]])),
         ("interface a+10%", dict(a=11.0)), ("interface a-10%", dict(a=9.0))]
for lab, kw in cases:
    pm = P2(**kw); gm = gamma2(b, W, pm)
    for ch in (0, 1):
        run("(a) %s, %s channel" % (lab, "parent" if ch == 0 else "daughter"), g_true[ch], gm[ch],
            "[theta* true %.3f / model %.3f]" % (th(pt, ch), th(pm, ch)))

# (b) tempered, common R --------------------------------------------------------------------------------------
D, v, nu, Rc, k, y = 0.18, 1.0, 0.8, 2.0, np.array([0.005, 0.1]), 1.0
def Ptemp(w):
    z1, z2 = 1j * w + k[0], 1j * w + k[1]
    c = Rc * 1.0 ** (nu - 1)
    p1, p2 = c * z1 ** nu, c * z2 ** nu
    o = -y * k[0] * (z2 ** nu - z1 ** nu) / (z2 - z1) * c          # (iwI - A)^nu, A_21 = y k_1  -> (iwI-A)_21 = -y k_1
    return p1, p2, o
gt = gamma(b, W, D, v, [Rc, Rc], None, None, nu, Pfun=Ptemp)
for lab, kap in [("same k (kappa = R k)", Rc * k), ("kappa matched at w=0 (R k^nu)", Rc * k ** nu)]:
    gm = gamma(b, W, D, v, [Rc, Rc], list(kap), y * (Rc * k[0]) / kap[0] if False else y, nu)
    # model daughter production: additive model has P_21 = -y kappa_1; keep y (mass yield)
    for ch in (0, 1):
        run("(b) tempered truth vs additive, %s, %s" % (lab, "parent" if ch == 0 else "daughter"), gt[ch], gm[ch])

# (c) species-dependent nu --------------------------------------------------------------------------------------
Rv, kv = [2.0, 1.0], [0.01, 0.1]
def Pnu(w):
    s1, s2 = lam(w, 0.8), lam(w, 0.9)
    return Rv[0] * s1 + kv[0], Rv[1] * s2 + kv[1], -1.0 * kv[0] + 0 * s1
gt = gamma(b, W, D, v, Rv, None, None, 0.8, Pfun=Pnu); gm = gamma(b, W, D, v, Rv, kv, 1.0, 0.8)
run("(c) truth nu=(0.8,0.9), model nu=0.8: parent", gt[0], gm[0], "(triangular immunity expected: identical)")
run("(c) truth nu=(0.8,0.9), model nu=0.8: daughter", gt[1], gm[1])
gm9 = gamma(b, W, D, v, Rv, kv, 1.0, 0.9)
run("(c') truth nu=(0.8,0.9), model nu=0.9: daughter", gt[1], gm9[1])

# (d) omitted intermediate (one layer, nu = 1, Dirichlet), channel = species 3 --------------------------------------
def gamma3(bb, w, R3, kap3, yy):
    s = lam(w, 1.0); p = [R3[i] * s + kap3[i] for i in range(3)]
    h = [np.exp(bb * mum(pi, D, v)) for pi in p]
    q2, q3 = yy[0] * kap3[0], yy[1] * kap3[1]
    dd = (h[0] / ((p[0] - p[1]) * (p[0] - p[2])) + h[1] / ((p[1] - p[0]) * (p[1] - p[2])) + h[2] / ((p[2] - p[0]) * (p[2] - p[1])))
    return q2 * q3 * dd                                   # (P)_32 (P)_21 h[p1,p2,p3], P_21 = -q2, P_32 = -q3
for lab, R3 in [("(d1) vG NH4->NO2->NO3, R=(2,1,1)", [2.0, 1.0, 1.0]), ("(d2) mobile intermediate R=(3,1,2)", [3.0, 1.0, 2.0]),
                ("(d3) sorbed intermediate R=(3,5,2)", [3.0, 5.0, 2.0])]:
    kap3 = [0.01 * R3[0] / 2, 0.1 * R3[1], 0.0]          # keep k_1 = 0.005, k_2 = 0.1 (kappa = R k); final product stable
    for bb in [20.0, 50.0]:
        gt3 = gamma3(bb, W, R3, kap3, [1.0, 1.0])
        gm3 = gamma(bb, W, D, v, [R3[0], R3[2]], [kap3[0], 0.0], 1.0, 1.0)[1]
        tht = bb * np.sqrt(min(R3) / D); thm = bb * np.sqrt(min(R3[0], R3[2]) / D)
        run("%s, b=%g, species-3 channel" % (lab, bb), gt3, gm3, "[theta* true %.2f / model %.2f]" % (tht, thm))

# (e) D +-30 %, parent, one layer ---------------------------------------------------------------------------------
gt = gamma(b, W, D, v, [2.0, 1.0], [0.01, 0.1], 1.0, 0.8)
for lab, Dm in [("D-30% (model more attenuating)", 0.7 * D), ("D+30%", 1.3 * D)]:
    gm = gamma(b, W, Dm, v, [2.0, 1.0], [0.01, 0.1], 1.0, 0.8)
    run("(e) %s, parent, nu=0.8, b=20" % lab, gt[0], gm[0])
json.dump(res, open(RESDIR + 'misspecification.json', 'w'), indent=1)
