# sign of the interface conversion coefficient tau_{s2 s1} = w2_{s2}^T A'^{-1} v1_{s1} over random draws (m=3,4)
# restricted to parameter sets where (s1,s2), s1<s2, is the unique optimal monotone path for some target i>=s2.
from _paths import RESDIR, SCRIPTS, DATA
import mpmath as mp, sys, random
from mpsymbol import *
exec(open(SCRIPTS + 'fastest_path_coefficients.py').read().split('def run(')[0].split('from mpsymbol import *')[1])
mp.mp.dps = 30
def tau(L1, L2, s1, s2):
    eta = L2.phi*L2.D/(L1.phi*L1.D)
    Ap = (mp.eye(L1.m) + eta*mp.sqrt(L1.D/L2.D)*fN(L1, lambda z: z**-0.5)*fN(L2, lambda z: mp.sqrt(z)))/2
    P2 = proj(L2, s2); P1 = proj(L1, s1)
    # Pi = v w^T with v_s = w_s = 1 at index s: tau = (Pi2 A'^-1 Pi1)[s2,s1]
    return (P2*lower_inv(Ap)*P1)[s2, s1]
random.seed(11); stats = {}
for trial in range(4000):
    m = random.choice([3, 4])
    def rl(D, phi, v):
        return Layer(D=D, v=v, phi=phi, R=[random.uniform(1, 6) for _ in range(m)], kap=[random.uniform(0.01, 1) for _ in range(m)], y=[random.uniform(0.1, 1) for _ in range(m-1)])
    D1, D2 = random.uniform(0.2, 5), random.uniform(0.2, 5); p1, p2 = random.uniform(0.2, 0.5), random.uniform(0.2, 0.5)
    L1 = rl(D1, p1, 1.0); L2 = rl(D2, p2, p1/p2)
    a = random.uniform(0.5, 5); b = a + random.uniform(0.5, 5)
    for i in range(2, m+1):
        th, best, Li, ties = leading(L1, L2, a, b, i)
        if best[0] < best[1] and not ties:
            t = tau(L1, L2, best[0], best[1])
            k = (m, best[0]+1, best[1]+1)
            st = stats.setdefault(k, [0, 0, mp.inf])
            st[0 if t > 0 else 1] += 1; st[2] = min(st[2], abs(t))
for k in sorted(stats): print("(m,s1,s2)=%s: #tau>0=%d, #tau<0=%d, min|tau|=%s" % (k, stats[k][0], stats[k][1], mp.nstr(stats[k][2], 3)))
