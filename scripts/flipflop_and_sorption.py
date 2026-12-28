# (1) Flip-flop at R1=R2 (identifiability proposition(vii)); (2) PPDB sensitivity atrazine/DEA (better channel flips)
from _paths import RESDIR, SCRIPTS, DATA
import numpy as np, mpmath as mp, sys
from mpsymbol import *
exec(open(SCRIPTS + 'grid_lp_crosscheck.py').read().split('out = {}')[0])
mp.mp.dps = 40
print("=== (1) R1 = R2 flip-flop: theta=(k1,k2,y) vs theta'=(k2,k1,y k1/k2); one layer D=v=5, R=(2,2), nu=0.8, b=50 ===")
D, v, R, nu, b = 5, 5, 2, 0.8, 50.0
k1, k2, y = 0.02, 0.1, 0.5
A = Layer(D=D, v=v, phi=1, R=[R, R], kap=[k1, k2], y=[y]); B = Layer(D=D, v=v, phi=1, R=[R, R], kap=[k2, k1], y=[y*k1/k2])
q = y*k1; dk = k2 - k1
for w in [1e1, 1e2, 1e3, 1e4, 1e5]:
    ga = symbol(w, nu, A, A, 1.0, [b])[0]; gb = symbol(w, nu, B, B, 1.0, [b])[0]
    ra, rb = ga[1]/ga[0], gb[1]/gb[0]
    sp = mp.sqrt(4*D*R*lam_of(w, nu))
    print("  w=%7.0e: (rho'-rho)*sigma'^2/(q b^2 dk) = %s ; rho*sigma'/(q b) = %s" % (w, mp.nstr((rb-ra)*sp**2/(q*b**2*dk), 8), mp.nstr(ra*sp/(q*b), 8)))
print("=== (2) PPDB sensitivity, atrazine->DEA (soil assumed: rho_b=1.5, theta=0.3, foc=0.01, v=2 cm/d, alphaL=5 cm), nu=0.9, beta=1, prior t_c=10 d, T=1 ===")
def chain(Koc1, Koc2):
    Rr = [1 + 1.5*0.01*K/0.3 for K in (Koc1, Koc2)]
    kap = [Rr[0]*np.log(2)/66, Rr[1]*np.log(2)/170]
    return Layer(D=10.0, v=2.0, phi=0.3, R=Rr, kap=kap, y=[0.21*187.63/215.68]), Rr, kap
ws = np.unique(np.concatenate([[0.0], np.logspace(-6, 2, 2000)]))
for K1, K2 in [(100, 110), (100, 79), (174, 110), (174, 79)]:
    L, Rr, kap = chain(K1, K2)
    sign = (Rr[0]-Rr[1])*(kap[1]-kap[0])
    line = "  Koc (atr,DEA)=(%d,%d): R=(%.2f,%.2f) sign-cond %s |" % (K1, K2, Rr[0], Rr[1], "holds" if sign > 0 else "fails")
    for bb in [20.0, 50.0, 100.0]:
        lg, _ = tables(L, L, 1.0, bb, 0.9, ws)
        lw = np.log1p((10*ws)**2)
        r = []
        for d in [1e-4, 1e-6]:
            ep = np.sqrt(single_channel(np.zeros(len(ws)), lw, 2*lg[:, 0], 1.0, d)); ed = np.sqrt(single_channel(np.zeros(len(ws)), lw, 2*lg[:, 1], 1.0, d))
            r.append("%s" % ("M" if ep < ed else "C"))
        line += " b=%g:%s" % (bb, "/".join(r))
    print(line + "   (M = parent better, C = daughter better; d=1e-4/1e-6)")
