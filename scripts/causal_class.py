"""Two-point lower bounds for the causal and the causal nonnegative input classes.
Test pairs: f0 = A psi_L >= 0, h = A psi_L cos(Omega t), psi_L(t) = L^(-1/2) psi(t/L),
psi = Ingham-type infinite convolution of normalised indicators on [0, a_k], a_k = k^(-4/3)/zeta(4/3)  (support [0,1], psi >= 0,
|psi^(xi)| <= e * exp(-(a1|xi|/(2e))^(3/4))  -- here truncated at K = 100   # finite convolution: psi is C^98, nonnegative, support [0, sum a_k] -- enough for the numerical bounds (beta <= 2) factors).
Both f0 + h and f0 - h are causal, nonnegative, real; they give identical data when the noise is -+Gamma h^, which is
admissible iff ||Gamma_i h^|| <= delta_i.  Hence (two-point bound)  e_+(delta) >= ||T h^||  whenever
max ||f0 +- h||_beta <= E.  Causal class without positivity: use +-h alone (||h||_beta <= E).
LB_+(delta) = max over (Omega, L) of that bound; compared with the non-causal optimal value (upper bound for both classes).
"""
from _paths import RESDIR, SCRIPTS, DATA
import sys, json, numpy as np
import twochannel as bc
from scipy.special import zeta
K = 100   # finite convolution: psi is C^98, nonnegative, support [0, sum a_k] -- enough for the numerical bounds (beta <= 2)
ak = np.arange(1, K + 1) ** (-4.0 / 3) / zeta(4.0 / 3)
def psihat(xi):
    xi = np.asarray(xi, float); out = np.ones(xi.shape, complex)
    for a in ak:
        out *= np.sinc(a * xi / (2 * np.pi)) * np.exp(-0.5j * a * xi)     # FT of 1_[0,a]/a: e^{-i a xi/2} sin(a xi/2)/(a xi/2)
    return out
def grid_for(Om, L):
    xi = np.concatenate([np.linspace(-60, 60, 2401), np.linspace(-400, 400, 801)])
    cs = [-Om, 0.0, Om]
    parts = [c + xi / L for c in cs] + [np.linspace(-2 * Om - 30, 2 * Om + 30, 6001)]
    return np.unique(np.concatenate(parts))
def norms(b, Om, L, beta, tc, T_fun, chans):
    w = grid_for(Om, L); wa = np.abs(w)
    p0 = np.sqrt(L) * psihat(L * w)                                     # FT of psi_L at w
    ph = 0.5 * np.sqrt(L) * (psihat(L * (w - Om)) + psihat(L * (w + Om)))   # FT of psi_L cos(Om t)
    pw = bc.prior(wa, beta, tc)
    g1, g2 = bc.G12(b, wa); g1 = np.where(w < 0, np.conj(g1), g1); g2 = np.where(w < 0, np.conj(g2), g2)
    I = lambda x: np.sqrt(np.trapezoid(np.abs(x) ** 2, w))
    nplus = I(np.sqrt(pw) * (p0 + ph)); nminus = I(np.sqrt(pw) * (p0 - ph)); nh = I(np.sqrt(pw) * ph)
    Tw = T_fun(wa); Tw = np.where(w < 0, np.conj(Tw), Tw)
    tgt = I(Tw * ph)
    dat = {1: I(g1 * ph), 2: I(g2 * ph)}
    return max(nplus, nminus), nh, tgt, [dat[i] for i in chans]
TABS = {}
def lower_bounds(b, chans, deltas, beta=1.0, tc=1.0, T_fun=lambda w: np.ones_like(w),
                 Oms=None, Ls=(3, 10, 30, 100, 300, 1e3, 1e4, 1e5, 1e6, 1e8, 1e10)):
    if Oms is None: Oms = np.concatenate([np.linspace(0.03, 1.2, 40), [bc.W0[1.0]], np.linspace(1.3, 12, 30)])
    key = (b, beta, tc)
    if key not in TABS:
        TABS[key] = [(L, Om) + norms(b, Om, L, beta, tc, T_fun, [1, 2]) for L in Ls for Om in Oms]
    tab = [(L, Om, npm, nh, tgt, [dat[i - 1] for i in chans]) for (L, Om, npm, nh, tgt, dat) in TABS[key]]
    out = {}
    for d in deltas:
        bp = bc_ = (0, None)
        best_p, best_c = 0.0, 0.0; arg_p = arg_c = None
        for (L, Om, npm, nh, tgt, dat) in tab:
            sdat = max(x / d for x in dat) if dat else 0.0      # equal delta on every measured channel
            Ap = min(1.0 / npm, 1.0 / sdat if sdat > 0 else np.inf); Ac = min(1.0 / nh, 1.0 / sdat if sdat > 0 else np.inf)
            if Ap * tgt > best_p: best_p, arg_p = Ap * tgt, (L, Om)
            if Ac * tgt > best_c: best_c, arg_c = Ac * tgt, (L, Om)
        out[d] = dict(LB_pos=best_p, arg_pos=arg_p, LB_causal=best_c, arg_causal=arg_c)
    return out
if __name__ == '__main__':
    b1, w0 = bc.B1[1.0], bc.W0[1.0]
    deltas = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
    w = bc.wgrid(); pw = bc.prior(w, 1, 1)
    res = {}
    F = (1 + w0 ** 2) ** -0.5; Fp = (2 + (1 + w0 ** 2)) ** -0.5
    print("floor F = %.5f (non-causal = causal), F_+ = E/sqrt(2 + w(omega0)) = %.5f (proved lower bound, causal nonnegative)" % (F, Fp))
    # (a) blind-depth floor convergence at b1, daughter only, Omega = omega0, L -> infinity
    print("(a) b = b1, daughter only, Omega = omega0, delta -> data norm only")
    for L in [10, 100, 1000, 1e4, 1e5]:
        npm, nh, tgt, dat = norms(b1, w0, L, 1.0, 1.0, lambda x: np.ones_like(x), [2])
        print("   L=%7.0e h: target/max||f0+-h|| = %.5f (-> F_+), target/||h|| = %.5f (-> F), ||G2 h||/max||f0+-h|| = %.2e"
              % (L, tgt / npm, tgt / nh, dat[0] / npm))
        res.setdefault('floor_conv', []).append(dict(L=L, pos=tgt / npm, causal=tgt / nh, data=dat[0] / npm))
    # (b) lower bounds vs non-causal optimal values, boundary target, b1 and 20 cm
    for b in [b1, 20.0]:
        g1, g2 = bc.G12(b, w); T = np.ones_like(w)
        for chans, lab in [([1], 'par'), ([2], 'dau'), ([1, 2], 'both')]:
            lb = lower_bounds(b, chans, deltas)
            rows = []
            for d in deltas:
                nc = bc.two_channel(g1, g2, T, pw, 1.0, d if 1 in chans else None, d if 2 in chans else None)[0]
                rows.append(dict(d=d, noncausal=nc, **lb[d]))
            res['b=%.3f,%s' % (b, lab)] = rows
            print("b=%.3f %4s: " % (b, lab) + ' '.join("d=%.0e nc %.3f | causal>=%.3f pos>=%.3f;" % (r['d'], r['noncausal'], r['LB_causal'], r['LB_pos']) for r in rows))
    json.dump(res, open(RESDIR + 'causal_class.json', 'w'), indent=1, default=str)
