"""Semi-synthetic column.
Part 1 (data): fit the homogeneous 12.5-m column of Huang et al. (1995) (BTCs at 100..1200 cm, HydroShare workbook
  of Ghanbarian 2025, sheet 'Huang et al. (1995) Homogeneous'; step injection C/C0) with the one-layer model of the paper,
  conservative tracer (R = 1, kappa = 0), Dirichlet step inlet: C(x,s) = exp(x mu^-(tau^(nu-1) s^nu)) / s, tau = 1 min (assumed).
  Joint least squares over all depths for (v, D) with nu = 1 and for (v, D, nu); damped-FFT Laplace inversion (numpy).
  Per-depth classical fits of D to report scale dependence.
Part 2 (assumed): semi-synthetic chain = fitted hydraulics + vG (1985) nitrification reaction parameters R = (2,1),
  kappa = (0.01, 0.1) 1/h = (1.667e-4, 1.667e-3) 1/min, y = 1 (transplanted to this sand: an assumption).
  Unknown input f(t): two fertiliser applications (sin^2 pulses, 120 min, at t = 0 and 1000 min).  Sensor depth b = 400, 1000 cm.
  Hourly-like sampling dt = 5 min; white noise sd = eta * max c_1(b,.), eta = 0.01, same sd on both channels; 200 replicates.
  Reconstruction of f on [0, T] from S = {1}, {2}, {1,2}:
   * deterministic (optimal-recovery theorem): L2-optimal multiplier method; prior |w f^|, w = (1+(t_c w)^2)^(1/2), t_c = 60 min (assumed),
     E = 1.1 * true value (assumed); delta_i = 1.1 * (expected noise norm) (assumed); reports e_opt (L2 bound) and the realised error;
     pointwise band from the point-evaluation bound  |f(t0) - f~(t0)| <= (1/N) (sum_k 1/Lambda_k)^(1/2) (lambda.c)^(1/2),
     minimised over lambda (method = that lambda's multiplier);
   * Gaussian-process (Bayes) band: f^_k ~ CN(0, s / w_k^2) with s by maximum marginal likelihood (sigma known),
     posterior mean and the pointwise 95 % band +-1.96 sd (stationary: constant width); frequentist coverage of the FIXED
     truth over replicates, pointwise (mean over t) and simultaneous.
Usage: python semi_synthetic.py NREP
"""
from _paths import RESDIR, SCRIPTS, DATA
import numpy as np, pandas as pd, json, sys, time
from scipy.optimize import least_squares, minimize_scalar, minimize
from onelayer import gamma, e_single
XL = DATA + 'HydroShare_Ghanbarian2025_BTC.xlsx'

# ---------------------------------------------------------------- Part 1: fit Huang homogeneous column
def load_huang():
    df = pd.read_excel(XL, sheet_name='Huang et al. (1995) Homogeneous', header=None)
    data = []
    for j in range(12):
        x = float(str(df.iloc[1, 2 * j]).split()[0])
        t = pd.to_numeric(df.iloc[3:, 2 * j], errors='coerce').values; c = pd.to_numeric(df.iloc[3:, 2 * j + 1], errors='coerce').values
        m = np.isfinite(t) & np.isfinite(c) & (t > 0.5); data.append((x, t[m], c[m]))
    return data

M_T = 24
kk = np.arange(1, M_T)
def talbot(Ffun, t):
    """fixed Talbot (Abate-Valko) inversion, vectorised over t (t > 0)."""
    t = np.atleast_1d(t); r = 2 * M_T / (5 * t)
    th = kk * np.pi / M_T
    s0 = r                                                          # k = 0 node
    sk = r[:, None] * th[None, :] * (1 / np.tan(th[None, :]) + 1j)
    sig = th + (th / np.tan(th) - 1) / np.tan(th)
    val = 0.5 * np.exp(s0 * t) * Ffun(s0 + 0j).real
    val = val + np.sum((np.exp(sk * t[:, None]) * Ffun(sk) * (1 + 1j * sig[None, :])).real, axis=1)
    return r / M_T * val

def btc(x, t, v, D, nu, tau=1.0, P=6000.0, NF=2 ** 15, gP=24.0):
    """step response C(x,t) by damped-FFT Laplace inversion on s = g + i w (g P = 24: wrap-around error ~ e^-24 e^(g t)
    with t <= P/2 -> ~ e^-12), linear interpolation to t.  (Fixed Talbot fails here: high-Peclet fronts act as delays.)"""
    g = gP / P; dt = P / NF
    w = 2 * np.pi * np.fft.fftfreq(NF, d=dt); s = g + 1j * w
    z = tau ** (nu - 1) * s ** nu
    F = np.exp(-2 * x * z / (v + np.sqrt(v * v + 4 * D * z))) / s
    tn = np.arange(NF) * dt
    cn = np.exp(g * tn) * np.real(np.fft.ifft(F)) / dt
    return np.interp(t, tn[:NF // 2], cn[:NF // 2])

def fit_huang(data):
    out = {}
    def res(p, nu_free):
        v, D = np.exp(p[0]), np.exp(p[1]); nu = 1 / (1 + np.exp(-p[2])) if nu_free else 1.0
        return np.concatenate([btc(x, t, v, D, nu) - c for (x, t, c) in data])
    n = sum(len(t) for _, t, _ in data)
    r1 = least_squares(res, [np.log(0.6), np.log(1.0), 0.0], args=(False,), x_scale=1.0)
    r2 = least_squares(res, [r1.x[0], r1.x[1], 3.0], args=(True,))
    for lab, r, k in [('ADE nu=1', r1, 2), ('fractional nu', r2, 3)]:
        rss = 2 * r.cost; out[lab] = dict(v=float(np.exp(r.x[0])), D=float(np.exp(r.x[1])),
                                         nu=float(1 / (1 + np.exp(-r.x[2]))) if k == 3 else 1.0,
                                         rmse=float(np.sqrt(rss / n)), aic=float(n * np.log(rss / n) + 2 * k), n=n)
    per = []
    for (x, t, c) in data:
        rr = least_squares(lambda p: btc(x, t, np.exp(p[0]), np.exp(p[1]), 1.0) - c, r1.x[:2])
        per.append(dict(x=x, v=float(np.exp(rr.x[0])), D=float(np.exp(rr.x[1])), alpha_L=float(np.exp(rr.x[1]) / np.exp(rr.x[0]))))
    out['per_depth_ADE'] = per
    # check of the inversion: ADE nu=1 Ogata-Banks-type closed form vs Talbot
    from scipy.special import erfc, erfcx
    v, D, x = out['ADE nu=1']['v'], out['ADE nu=1']['D'], 400.0; tt = np.array([400.0, 700.0, 1000.0])
    zz = (x + v * tt) / (2 * np.sqrt(D * tt))                       # exp(vx/D) erfc(zz) = exp(vx/D - zz^2) erfcx(zz)
    ob = 0.5 * (erfc((x - v * tt) / (2 * np.sqrt(D * tt))) + np.exp(v * x / D - zz ** 2) * erfcx(zz))
    out['inversion_check_max_abs'] = float(np.max(np.abs(ob - btc(x, tt, v, D, 1.0))))
    return out

# ---------------------------------------------------------------- Part 2: semi-synthetic reconstruction
def pulses(t):
    f = np.zeros_like(t)
    for t0 in (0.0, 1000.0):
        m = (t >= t0) & (t <= t0 + 120); f[m] += np.sin(np.pi * (t[m] - t0) / 120) ** 2
    return f

def point_bound(G2s, w2, c):
    """min over lambda >= 0 of (1/N)(sum_k 1/Lambda_k)^(1/2)(lambda.c)^(1/2); Lambda = l0 w2 + sum l_i |G_i|^2 (two-sided sums)."""
    n = len(G2s)
    def f(z):
        lam_ = np.exp(np.concatenate([[0.0], z]))                   # l0 = 1 (homogeneity)
        L = lam_[0] * w2 + sum(lam_[i + 1] * G2s[i] for i in range(n))
        return 0.5 * np.log(np.sum(1 / L)) + 0.5 * np.log(lam_ @ c)
    best = None
    for z0 in [np.full(n, a) for a in np.linspace(-30, 40, 29)]:
        r = minimize(f, z0, method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-10, maxiter=4000))
        if best is None or r.fun < best.fun: best = r
    lam_ = np.exp(np.concatenate([[0.0], best.x]))
    N = len(w2)
    return np.exp(best.fun) / N, lam_                               # f(t0) = (1/N) sum_k f^_k e^{i w_k t0}

def main(nrep):
    t0 = time.time(); res = {}
    data = load_huang(); fit = fit_huang(data); res['huang_fit'] = fit
    print("Huang homogeneous column fit (12 depths, n=%d points):" % fit['ADE nu=1']['n'])
    for lab in ('ADE nu=1', 'fractional nu'):
        f_ = fit[lab]; print("   %-14s v=%.4f cm/min D=%.4f cm2/min nu=%.4f RMSE=%.4f AIC=%.1f" % (lab, f_['v'], f_['D'], f_['nu'], f_['rmse'], f_['aic']))
    print("   per-depth ADE alpha_L = D/v (cm):", [round(p['alpha_L'], 2) for p in fit['per_depth_ADE']])
    print("   inversion vs closed form (ADE) max abs err: %.1e" % fit['inversion_check_max_abs'])
    hyd = fit['fractional nu'] if fit['fractional nu']['aic'] < fit['ADE nu=1']['aic'] else fit['ADE nu=1']
    v, D, nu = hyd['v'], hyd['D'], hyd['nu']
    R, kap, y = [2.0, 1.0], [0.01 / 60, 0.1 / 60], 1.0
    tc, eta = 60.0, 0.01
    rng = np.random.default_rng(1995)
    for b in [400.0, 1000.0]:
        dt = 5.0; T = 2 * R[0] * b / v * 1.6 + 3000.0; N = int(T / dt); t = np.arange(N) * dt
        Nl = 8 * N; tl = np.arange(Nl) * dt; wl = 2 * np.pi * np.fft.fftfreq(Nl, d=dt)
        gl = gamma(b, np.abs(wl), D, v, R, kap, y, nu)
        gl = [np.where(wl >= 0, g, np.conj(g)) for g in gl]
        Fl = np.fft.fft(pulses(tl)); c = [np.real(np.fft.ifft(g * Fl))[:N] for g in gl]
        tail = max(abs(ci[-10:]).max() for ci in c) / abs(c[0]).max()
        w = 2 * np.pi * np.fft.fftfreq(N, d=dt); G = [np.where(w >= 0, g, np.conj(g)) for g in gamma(b, np.abs(w), D, v, R, kap, y, nu)]
        w2 = 1 + (tc * w) ** 2; f_true = pulses(t); Fh = np.fft.fft(f_true)
        sig = eta * np.abs(c[0]).max()
        E = 1.1 * np.sqrt(np.sum(w2 * np.abs(Fh) ** 2)); dl = 1.1 * np.sqrt(N * N * sig ** 2)   # sum_k |noise_k|^2 = N^2 sigma^2 (expected)
        se2 = N * sig ** 2                                          # E|noise_k|^2 (complex DFT coefficient)
        Da = kap[0] * b / v
        sets = {'parent': [0], 'daughter': [1], 'both': [0, 1]}
        pre = {}
        for nm, S in sets.items():
            G2s = [np.abs(G[i]) ** 2 for i in S]
            # L2-optimal lambda on the DFT grid: one channel exact envelope; two channels: LP (s4_lp.lp)
            if len(S) == 1:
                from onelayer import dual_single
                l0, l = dual_single(G[S[0]], 1.0, w2, E, dl); lamv = np.array([l0, l])
                eL2 = float(e_single(G[S[0]], np.ones(N), w2, E, [dl])[0])
            else:
                src = open(SCRIPTS + 'grid_lp_crosscheck.py').read().split('out = {}')[0]; ns = {}
                exec(src, ns)
                pv, mu, dv, h = ns['lp'](np.zeros(N), np.log(w2), np.log(np.maximum(np.array(G2s).T, 1e-300)), E, [dl, dl])
                lamv = mu / np.array([E ** 2, dl ** 2, dl ** 2]); eL2 = float(np.sqrt(pv))
            L = lamv[0] * w2 + sum(lamv[i + 1] * G2s[i] for i in range(len(S)))
            alphaL2 = [lamv[i + 1] * np.conj(G[S[i]]) / L for i in range(len(S))]
            ept, lp_ = point_bound(G2s, w2, np.array([E ** 2] + [dl ** 2] * len(S)))
            Lp = lp_[0] * w2 + sum(lp_[i + 1] * G2s[i] for i in range(len(S)))
            alphaP = [lp_[i + 1] * np.conj(G[S[i]]) / Lp for i in range(len(S))]
            pre[nm] = dict(S=S, eL2=eL2, ept=float(ept), aL2=alphaL2, aP=alphaP)
        stats = {nm: dict(relL2=[], cov_det=[], gp_cov_pt=[], gp_cov_sim=[], gp_sd=[], gp_relL2=[], s_hat=[]) for nm in sets}
        for rep in range(nrep):
            g = [np.fft.fft(c[i] + rng.normal(0, sig, N)) for i in range(2)]
            for nm, P in pre.items():
                S = P['S']
                est = np.real(np.fft.ifft(sum(P['aL2'][j] * g[S[j]] for j in range(len(S)))))
                estP = np.real(np.fft.ifft(sum(P['aP'][j] * g[S[j]] for j in range(len(S)))))
                stats[nm]['relL2'].append(np.linalg.norm(est - f_true) / np.linalg.norm(f_true))
                stats[nm]['cov_det'].append(np.mean(np.abs(estP - f_true) <= P['ept']))
                # GP: f^_k ~ CN(0, s/w2), data g_ik = G_ik f^_k + n_ik; marginal likelihood in s (sigma known)
                A = sum(np.abs(G[i]) ** 2 for i in S); bvec = sum(np.conj(G[i]) * g[i] for i in S)
                Pg = sum(np.abs(g[i]) ** 2 for i in S)
                def nll(ls):
                    s = np.exp(ls) / w2; d = se2 + s * A
                    # per k: -log p = (n_S) log(pi se2) - log(se2/d) + (Pg - s|b|^2/d)/se2
                    return np.sum(np.log(d / se2) + (Pg - s * np.abs(bvec) ** 2 / d) / se2)
                ls = minimize_scalar(nll, bounds=(-30, 30), method='bounded').x
                s = np.exp(ls) / w2; d = se2 + s * A
                mpost = s * bvec / d; vpost = s * se2 / d
                fm = np.real(np.fft.ifft(mpost)); sd = np.sqrt(np.sum(vpost)) / N
                # sd of the REAL part: the posterior is Hermitian-symmetric (real f), so Var f(t) = (1/N^2) sum_k v_k
                stats[nm]['gp_cov_pt'].append(np.mean(np.abs(fm - f_true) <= 1.96 * sd))
                stats[nm]['gp_cov_sim'].append(float(np.all(np.abs(fm - f_true) <= 1.96 * sd)))
                stats[nm]['gp_sd'].append(sd); stats[nm]['gp_relL2'].append(np.linalg.norm(fm - f_true) / np.linalg.norm(f_true))
                stats[nm]['s_hat'].append(ls)
        key = "b=%g" % b; res[key] = dict(Da1=Da, N=N, dt=dt, T=T, tail=float(tail), sigma=float(sig), E=float(E), delta=float(dl))
        print("b=%g cm: Da1=%.3f, N=%d, T=%.0f min, tail=%.1e, noise sd=%.2e (eta=1%%), peak daughter/parent=%.3f" % (
            b, Da, N, T, tail, sig, np.abs(c[1]).max() / np.abs(c[0]).max()))
        for nm in sets:
            st = stats[nm]; P = pre[nm]
            res[key][nm] = dict(e_opt_L2_rel=P['eL2'] / np.sqrt(np.sum(np.abs(Fh) ** 2)), point_halfwidth=P['ept'],
                                relL2_median=float(np.median(st['relL2'])), det_band_coverage_mean=float(np.mean(st['cov_det'])),
                                gp_sd=float(np.median(st['gp_sd'])), gp_cov_pointwise=float(np.mean(st['gp_cov_pt'])),
                                gp_cov_simultaneous=float(np.mean(st['gp_cov_sim'])), gp_relL2_median=float(np.median(st['gp_relL2'])))
            r_ = res[key][nm]
            print("   %-8s worst-case L2 bound (rel)=%.3f  realised rel.L2 err (median)=%.3f | det. point half-width=%.3f (coverage %.3f) | "
                  "GP: sd=%.3f, pointwise cov=%.3f, simultaneous cov=%.3f, rel.L2=%.3f" % (
                      nm, r_['e_opt_L2_rel'], r_['relL2_median'], r_['point_halfwidth'], r_['det_band_coverage_mean'],
                      r_['gp_sd'], r_['gp_cov_pointwise'], r_['gp_cov_simultaneous'], r_['gp_relL2_median']))
        np.savez_compressed(RESDIR + 'semi_synthetic_b%d_example.npz' % int(b), t=t, f_true=f_true, c1=c[0], c2=c[1])
        sys.stdout.flush()
    res['hydraulics_used'] = dict(v=v, D=D, nu=nu); res['runtime_s'] = time.time() - t0
    json.dump(res, open(RESDIR + 'semi_synthetic.json', 'w'), indent=1, default=float)

if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
