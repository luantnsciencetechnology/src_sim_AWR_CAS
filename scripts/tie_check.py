"""Misspecification theorem (v) for the tie R2 = R3 (vG nitrification NH4->NO2->NO3, R = (2,1,1), kappa = (0.01,0.1,0)).
Claim (one layer): if R2 = R3 < R1, |Gamma_3(truth)/Gamma~_3(model 1->3)| = O(|sigma|^-1) as |w| -> inf, hence bounded on R
(model has no real zero: (R1-R3)(kappa3-kappa1) < 0), so B_inf < inf.  Check: |ratio|*|sigma| tends to a constant;
also the predicted constant  (q1 q2 / q~) * b / (2 sqrt(D) * |(R3 - R1)| ... ) (from the divided-difference expansion).
"""
from _paths import RESDIR, SCRIPTS, DATA
import mpmath as mp
mp.mp.dps = 40
D, v, b = mp.mpf('0.18'), mp.mpf(1), mp.mpf(20)
R = [mp.mpf(2), mp.mpf(1), mp.mpf(1)]; kap = [mp.mpf('0.01'), mp.mpf('0.1'), mp.mpf(0)]; yy = [1, 1]
q1, q2 = yy[0] * kap[0], yy[1] * kap[1]; qt = yy[0] * kap[0]       # model 1->3: q~ = y kappa_1 (as in misspecification.py)
mu = lambda z: (v - mp.sqrt(v * v + 4 * D * z)) / (2 * D)
f = lambda z: mp.exp(b * mu(z))
def dd(pts):
    if len(pts) == 1: return f(pts[0])
    return (dd(pts[1:]) - dd(pts[:-1])) / (pts[-1] - pts[0])
print(" omega      |G3/G3~|        |G3/G3~|*|sigma|   predicted const")
for w in [1, 10, 100, 1e3, 1e4, 1e5, 1e6]:
    s = mp.mpc(0, w); p = [R[i] * s + kap[i] for i in range(3)]
    G3 = q1 * q2 * dd(p); G3m = -qt * dd([p[0], p[2]])
    r = abs(G3 / G3m)
    # leading term: ratio ~ -(q1 q2/q~) * f'(p3)/f(p3) = (q1 q2/q~) * b / sqrt(v^2 + 4 D p3)  ~ (q1q2/q~) b /(2 sqrt(D R3) sigma)
    pred = q2 * b / abs(mp.sqrt(v * v + 4 * D * p[2]))
    print("%8.0e  %.6e   %.6e   ratio/pred = %.6f" % (w, float(r), float(r * abs(mp.sqrt(s))), float(r / pred)))
# sup over a log grid (boundedness on R)
sup = max(abs(q1 * q2 * dd([R[i] * mp.mpc(0, w) + kap[i] for i in range(3)]) / (-qt * dd([R[0] * mp.mpc(0, w) + kap[0], R[2] * mp.mpc(0, w) + kap[2]])))
          for w in [10 ** (k / 20.0) for k in range(-100, 121)] + [0])
print("sup_w |G3/G3~| on 221 log points in [1e-5, 1e6] and w = 0: %.6f" % float(sup))
