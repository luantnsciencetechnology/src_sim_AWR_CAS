# Blind-depth lemma (ii)-(iii): zeros of the daughter channel symbol, one and two layers.
from _paths import RESDIR, SCRIPTS, DATA
import mpmath as mp, sys, random
from mpsymbol import *
mp.mp.dps = 50

def dmu_one(L, w, nu, tau=1):
    lam = lam_of(w, nu, tau); p = L.p(lam)
    return L.mum(p[0]) - L.mum(p[1])

def one_layer_blind(L, nu, tau=1, wlo=-6, whi=4, N=2000):
    """zeros of Re dmu on (0,inf) (log grid + bisection) and blind depths b_n = 2 pi n/|Im dmu|"""
    f = lambda lw: mp.re(dmu_one(L, mp.mpf(10)**lw, nu, tau))
    grid = [wlo + (whi-wlo)*k/N for k in range(N+1)]
    vals = [f(g) for g in grid]; roots = []
    for k in range(N):
        if vals[k]*vals[k+1] < 0:
            r = mp.findroot(f, (grid[k], grid[k+1]), solver='bisect' if False else 'anderson')
            roots.append(mp.mpf(10)**r)
    return roots, vals[0], vals[-1]

print("=== blind-depth lemma(ii): one layer, van Genuchten (1985) nitrification example (Cho 1971) ===")
print("v=1 cm/h, D=0.18 cm2/h, R=(2,1), kappa=(mu1 R1, mu2 R2)=(0.01,0.1) 1/h, y=1, tau=1 h")
VG = Layer(D=0.18, v=1.0, phi=1.0, R=[2, 1], kap=[0.01, 0.1], y=[1.0])
for nu in [1.0, 0.9, 0.8, 0.6]:
    roots, s0, sinf = one_layer_blind(VG, nu)
    print(" nu=%.2f: sign Re dmu at w=1e-6: %+d, at w=1e4: %+d; zeros w0 =" % (nu, mp.sign(s0), mp.sign(sinf)), [mp.nstr(r, 8) for r in roots])
    for w0 in roots:
        dm = dmu_one(VG, w0, nu)
        bn = [2*mp.pi*n/abs(mp.im(dm)) for n in (1, 2, 3)]
        lam = lam_of(w0, nu); p = VG.p(lam)
        Gc = VG.y[0]*VG.kap[0]/(p[1]-p[0])
        chk = [abs(Gc*(mp.exp(b*VG.mum(p[0]))-mp.exp(b*VG.mum(p[1]))))/abs(Gc*mp.exp(b*VG.mum(p[0]))) for b in bn]
        G2 = symbol(w0, nu, VG, VG, 1.0, [bn[0]])[0][1]
        print("   w0=%s 1/h (period %s h): b_n = %s cm; |Gamma2|/|G e^{b mu1}| = %s ; full-symbol |Gamma2(b1)| = %s"
              % (mp.nstr(w0, 6), mp.nstr(2*mp.pi/w0, 5), [mp.nstr(b, 6) for b in bn], [mp.nstr(c, 2) for c in chk], mp.nstr(abs(G2), 3)))
print("Diffusive test set (D=v=5, R=(2,1), k=(0.05,0.5) -> kappa=(0.1,0.5)):")
PL = Layer(D=5, v=5, phi=1, R=[2, 1], kap=[0.1, 0.5], y=[1.0])
for nu in [1.0, 0.8]:
    roots, _, _ = one_layer_blind(PL, nu)
    for w0 in roots:
        print("   nu=%.1f: w0=%s b1=%s" % (nu, mp.nstr(w0, 6), mp.nstr(2*mp.pi/abs(mp.im(dmu_one(PL, w0, nu))), 6)))

print("=== necessity of the sign condition (one layer): random scan for zeros of Re dmu when (R1-R2)(k2-k1)<=0 ===")
random.seed(1); bad = 0; tested = 0
for t in range(400):
    R1, R2 = random.uniform(1, 5), random.uniform(1, 5); k1, k2 = random.uniform(0, 1), random.uniform(0, 1)
    if (R1-R2)*(k2-k1) > 0: k1, k2 = k2, k1
    L = Layer(D=random.uniform(0.05, 5), v=random.uniform(0.05, 5), phi=1, R=[R1, R2], kap=[k1, k2], y=[1])
    nu = random.uniform(0.3, 1.0)
    roots, _, _ = one_layer_blind(L, nu, wlo=-5, whi=5, N=300)
    tested += 1; bad += len(roots)
print("  tested %d parameter sets violating the sign condition: zeros of Re dmu found = %d" % (tested, bad))
random.seed(2); cnt = {}
for t in range(200):
    R1, R2 = random.uniform(1, 5), random.uniform(1, 5); k1, k2 = random.uniform(0, 1), random.uniform(0, 1)
    if (R1-R2)*(k2-k1) < 0: k1, k2 = k2, k1
    L = Layer(D=random.uniform(0.05, 5), v=random.uniform(0.05, 5), phi=1, R=[R1, R2], kap=[k1, k2], y=[1])
    roots, _, _ = one_layer_blind(L, random.uniform(0.3, 1.0), wlo=-7, whi=7, N=600)
    cnt[len(roots)] = cnt.get(len(roots), 0) + 1
print("  sign condition satisfied (200 random sets): histogram {#zeros of Re dmu on (1e-7,1e7): count} =", cnt)

print("=== blind-depth lemma(iii): two layers. Layer 2 = nitrification set; layer 1 = synthetic topsoil ===")
L2 = Layer(D=0.18, v=1.0, phi=0.35, R=[2, 1], kap=[0.01, 0.1], y=[1.0])
L1 = Layer(D=0.25, v=0.35/0.45, phi=0.45, R=[3, 1.2], kap=[0.05, 0.3], y=[1.0])
a = 20.0
def two_layer_parts(w, nu, L1, L2, a, tau=1):
    lam = lam_of(w, nu, tau); p1, p2 = L1.p(lam), L2.p(lam)
    eta = L2.phi*L2.D/(L1.phi*L1.D)
    M2 = matfun_bidiag(L2.mum, p2, L2.c())
    Cm = matfun_bidiag(lambda z: L1.Cfun(-a, z), p1, L1.c()); Sm = matfun_bidiag(lambda z: L1.Sfun(-a, z), p1, L1.c())
    W = Cm + eta*Sm*M2
    K = W[1, 0]/W[1, 1]; G2 = L2.y[0]*L2.kap[0]/(p2[1]-p2[0]); dm = L2.mum(p2[0]) - L2.mum(p2[1])
    return K, G2, dm
def blind_two(nu, nmax=6, L1=L1, L2=L2, a=a, wlo=-4, whi=2, N=600):
    res = []
    for n in range(-nmax, nmax+1):
        def F(lw):
            K, G2, dm = two_layer_parts(mp.mpf(10)**lw, nu, L1, L2, a)
            s = (mp.log(1 + K/G2) + 2j*mp.pi*n)/dm
            return mp.im(s), mp.re(s)
        grid = [wlo + (whi-wlo)*k/N for k in range(N+1)]; vals = [F(g) for g in grid]
        for k in range(N):
            if vals[k][0]*vals[k+1][0] < 0 and abs(vals[k][0]) < 50 and abs(vals[k+1][0]) < 50:
                lo, hi, flo = mp.mpf(grid[k]), mp.mpf(grid[k+1]), vals[k][0]
                for it in range(120):
                    mid = (lo+hi)/2; fm = F(mid)[0]
                    if fm*flo > 0: lo, flo = mid, fm
                    else: hi = mid
                r = (lo+hi)/2
                if abs(F(r)[0]) > 1e-20: continue   # branch jump of Log, not a root
                s = F(r)[1]
                if s > 0:
                    w = mp.mpf(10)**r; b = a + s
                    G = symbol(w, nu, L1, L2, a, [b, b-0.5])
                    rel = abs(G[0][1])/abs(G[1][1])
                    Gb = brute(w, nu, L1, L2, a, [b])[0][1]
                    res.append((n, w, b, rel, abs(Gb)/abs(G[1][1])))
    return res
for nu in [1.0, 0.8]:
    print(" nu=%.1f (two layers, a=20 cm):" % nu)
    for (n, w, b, rel, relb) in sorted(blind_two(nu), key=lambda t: t[2]):
        print("   n=%+d  w=%s 1/h  b=%s cm   |Gamma2(b)|/|Gamma2(b-0.5)| = %s (closed), %s (brute)" % (n, mp.nstr(w, 7), mp.nstr(b, 7), mp.nstr(rel, 2), mp.nstr(relb, 2)))
    roots, _, _ = one_layer_blind(L2, nu)
    for w0 in roots:
        print("   layer-2 w0 = %s, spacing 2pi/|Im dmu2(w0)| = %s cm (asymptotic spacing of b_n)" % (mp.nstr(w0, 7), mp.nstr(2*mp.pi/abs(mp.im(dmu_one(L2, w0, nu))), 7)))
print("=== two layers, layer 2 VIOLATES the sign condition (swap kappa), layer 1 satisfies it ===")
L2b = Layer(D=0.18, v=1.0, phi=0.35, R=[2, 1], kap=[0.1, 0.01], y=[1.0])
L1b = Layer(D=0.25, v=0.35/0.45, phi=0.45, R=[3, 1.2], kap=[0.05, 0.3], y=[1.0])
for nu in [1.0]:
    r = blind_two(nu, nmax=6, L1=L1b, L2=L2b, a=a)
    print("  blind depths found (|n|<=6, w in [1e-4,1e2]):", [(n, mp.nstr(w, 5), mp.nstr(b, 6), mp.nstr(rel, 2)) for (n, w, b, rel, _) in r])
