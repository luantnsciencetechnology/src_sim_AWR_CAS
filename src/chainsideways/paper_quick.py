"""Quick recomputation of the key numbers of the paper (main text and Supplementary Material).

Every value is computed from scratch with the certified solvers (no LP solver is used):
  * one-channel errors: exact grid value from the upper concave envelope (analysis.onelayer.e_single)
    or the convex elimination solver (chainsideways.recovery.eopt_cvx);
  * two-channel errors: analysis.twochannel.two_channel (convex elimination of lambda0, nested golden search,
    lower bound by exact enumeration of basic solutions on the active atoms) plus the 4x refined dual check.
Output: a flat dict {key: float} written to <out>/paper_quick.json.  Keys are referenced by
expected/paper_numbers.json; run_all.py --compare checks them against the numbers printed in the paper.
Run time about 1 min on one core.
"""
import json, os, time, warnings
import numpy as np
import mpmath as mp
from scipy.optimize import brentq

from .model import Params
from .chains import nitrification
from .blind import blind_one_layer, blind_two_layer, delta_layer
from .symbol_np import gamma2
from .recovery import eopt_cvx, freq_grid
from .paths import theta_star
from .experiments import worst_case_linear
from .analysis import twochannel as bc
from .analysis import onelayer as b2
from .analysis.mpsymbol import Layer, symbol
from .analysis.flux_inlet import closed_robin

warnings.filterwarnings("ignore")
D, V, R, KAP, Y = bc.D, bc.v, bc.R, bc.kap, bc.y          # nitrification, one layer


def G_robin(b, w, Rv=R, kv=KAP, nu=1.0):
    return b2.gamma(b, np.atleast_1d(np.asarray(w, float)), D, V, Rv, kv, Y, nu, robin=True)


def robin_zero(b0, w0, nu=1.0):
    """Newton for Gamma_2^R(b, w) = 0 (one layer), from a Dirichlet zero (b0, w0)."""
    z = np.array([b0, w0], float)
    f = lambda bb, ww: G_robin(bb, ww, nu=nu)[1][0]
    for _ in range(40):
        f0 = f(*z); hb, hw = 1e-7 * z[0], 1e-9
        A = (f(z[0] + hb, z[1]) - f(z[0] - hb, z[1])) / (2 * hb)
        B = (f(z[0], z[1] + hw) - f(z[0], z[1] - hw)) / (2 * hw)
        step = np.linalg.solve(np.array([[A.real, B.real], [A.imag, B.imag]]), [f0.real, f0.imag])
        z = z - step
        if np.max(np.abs(step) / np.abs(z)) < 1e-15:
            break
    return z[0], z[1], A, B


def run(out_dir, log=print):
    t0 = time.time(); Q = {}

    # ---------------------------------------------------------------- 1. blind depths, one layer (blind-depth lemma(ii),(iii),(vi))
    for nu in (1.0, 0.9, 0.8, 0.6):
        r = blind_one_layer(nitrification(nu))[0]
        Q['blindD_nu%g_w0' % nu] = r['omega0']
        for n, bn in enumerate(r['depths'], 1):
            Q['blindD_nu%g_b%d' % (nu, n)] = bn
    for tau in (0.1, 1.0, 10.0):
        r = blind_one_layer(nitrification(0.8).scaled(tau=tau))[0]
        Q['blindD_nu0.8_tau%g_b1' % tau] = r['depths'][0]; Q['blindD_nu0.8_tau%g_w0' % tau] = r['omega0']
    for nu, nmax in ((1.0, 3), (0.8, 1)):
        for n in range(1, nmax + 1):
            bR, wR, A, B = robin_zero(Q['blindD_nu%g_b%d' % (nu, n)], Q['blindD_nu%g_w0' % nu], nu)
            Q['blindR_nu%g_b%d' % (nu, n)] = bR; Q['blindR_nu%g_w%d' % (nu, n)] = wR
            Q['blindR_nu%g_shift%d' % (nu, n)] = Q['blindD_nu%g_b%d' % (nu, n)] - bR
    Q['period_flux_h'] = 2 * np.pi / Q['blindR_nu1_w1']; Q['period_dirichlet_h'] = 2 * np.pi / Q['blindD_nu1_w0']
    log('blind depths one layer done (%.0fs)' % (time.time() - t0))

    # ---------------------------------------------------------------- 2. two layers (blind-depth lemma(iv); Table tab:blind2, n = 1)
    mp.mp.dps = 30
    cfg = {'A': (Layer(0.25, 0.35 / 0.45, 0.45, [3, 1.2], [0.05, 0.3], [1.0]), Layer(0.18, 1.0, 0.35, [2, 1], [0.01, 0.1], [1.0]), 20.0, 35.168),
           'B': (Layer(0.18, 1.0, 1.0, [3, 1], [0.03, 0.2], [1.0]), Layer(0.18, 1.0, 1.0, [2, 1], [0.01, 0.1], [1.0]), 10.0, 24.284)}
    for name, (L1, L2, a, b0) in cfg.items():
        wst = min([mp.mpf(0.2) + k * mp.mpf(0.002) for k in range(201)],
                  key=lambda ww: abs(symbol(ww, 1.0, L1, L2, a, [mp.mpf(b0)])[0][1] / symbol(ww, 1.0, L1, L2, a, [mp.mpf(b0)])[0][0]))
        sol = {}
        for robin in (False, True):
            g = (lambda bb, ww: closed_robin(ww, 1.0, L1, L2, a, [bb])[0][0][1]) if robin else (lambda bb, ww: symbol(ww, 1.0, L1, L2, a, [bb])[0][1])
            st = (sol[False][0], sol[False][1]) if robin else (mp.mpf(b0), wst)
            sol[robin] = mp.findroot(lambda bb, ww: (mp.re(g(bb, ww)), mp.im(g(bb, ww))), st, tol=1e-20, maxsteps=60)
        Q['blind2_%s_dirichlet_b1' % name] = float(sol[False][0]); Q['blind2_%s_flux_b1' % name] = float(sol[True][0])
    # layer-1-only blind depths (surface layer violating the sign condition is the LOWER layer's exchange)
    for a in (5.0, 10.0, 15.0, 20.0, 25.0):
        pr = Params(a=a, D=[0.18, 0.18], v=[1., 1.], phi=[1., 1.], R=[[2, 1], [2, 1]], kap=[[0.01, 0.1], [0.1, 0.01]], y=[1.], nu=1.0)
        rr = blind_two_layer(pr)
        Q['blind_layer1only_a%g_n' % a] = len(rr)
        if rr: Q['blind_layer1only_a%g_b' % a] = rr[0]['b']
    log('two layers done (%.0fs)' % (time.time() - t0))

    # ---------------------------------------------------------------- 3. near-blind band constants, floor, noise conversion
    Q['cb_dirichlet'] = bc.cAB(1.0)[0]
    bR, wR, A, B = robin_zero(Q['blindD_nu1_b1'], Q['blindD_nu1_w0'])
    Q['cb_flux'] = abs((A * np.conj(B)).imag) / abs(B)
    Q['F_dirichlet'] = (1 + Q['blindD_nu1_w0'] ** 2) ** -0.5; Q['F_flux'] = (1 + wR ** 2) ** -0.5
    pl = np.logspace(-13, -2, 400)
    w = np.unique(np.concatenate([bc.wgrid(), wR * (1 + np.linspace(-0.05, 0.05, 2001)), wR * (1 + np.linspace(-1e-3, 1e-3, 801)),
                                  wR * (1 + np.concatenate([-pl, [0.0], pl]))]))
    T1 = np.ones_like(w); pw = bc.prior(w, 1.0, 1.0)
    fh = bc.pulse_hat(w); nf = bc.l2w(np.sqrt(pw) * fh, w)
    conv = {}
    for b in (5.0, 10.0, bR, 20.0, 30.0):
        g1, g2 = G_robin(b, w); conv[b] = (bc.l2w(g1 * fh, w) / nf, bc.l2w(g2 * fh, w) / nf)
    Q['r_parent_b1'], Q['r_daughter_b1'] = conv[bR]
    Q['abs_noise_ratio_b1'] = conv[bR][0] / conv[bR][1]
    for b in (5.0, 10.0):
        Q['abs_noise_ratio_b%g' % b] = conv[b][0] / conv[b][1]
    Q['MA_eta_parent_pct_b1'] = 100 * 1e-2 / conv[bR][0]; Q['MA_eta_daughter_pct_b1'] = 100 * 1e-2 / conv[bR][1]
    Q['MA_eta_parent_pct_b20'] = 100 * 1e-2 / conv[20.0][0]
    Fs = [(1 + (tc * wR) ** 2) ** (-beta / 2) for beta in (0.5, 1, 2) for tc in (0.1, 1, 10)]
    Q['F_flux_prior_max'], Q['F_flux_prior_min'] = max(Fs), min(Fs)
    Q['koc_from_log190'] = 10 ** 1.90; Q['v_over_D'] = V / D

    def tc_(g1, g2, b, d1, d2, beta=1.0, tc=1.0, T=None):
        pww = bc.prior(w, beta, tc)
        e, lo, l1, l2, l0 = bc.two_channel(g1, g2, T1 if T is None else T, pww, 1.0, d1, d2)
        if T is None:
            e = max(e, bc.refine_check(lambda bb, ww: G_robin(bb, ww), b, np.ones_like, w, beta, tc, 1.0, d1, d2, l1, l2))
        return e, lo

    # ---------------------------------------------------------------- 4. certified two-channel values at b1 (flux, MA)
    g1, g2 = G_robin(bR, w); gap = 0.0
    for d in (1e-3, 1e-5, 1e-7, 1e-9):
        ep = tc_(g1, g2, bR, d, None); ed = tc_(g1, g2, bR, None, d); eb = tc_(g1, g2, bR, d, d)
        Q['cert_b1_both_low_d%g' % d], Q['cert_b1_both_up_d%g' % d] = eb[1], eb[0]
        Q['cert_b1_gain_pct_d%g' % d] = 100 * (1 - eb[0] / min(ep[0], ed[0]))
        gap = max(gap, (eb[0] - eb[1]) / eb[0])
    Q['cert_b1_max_rel_gap'] = gap
    log('certified b1 done (%.0fs)' % (time.time() - t0))

    # ---------------------------------------------------------------- 5. channel comparison (Fig. 3): MR and MA
    for b in (5.0, 10.0, bR, 20.0, 30.0):
        g1, g2 = G_robin(b, w); r1, r2 = conv[b]; tag = 'b1' if b == bR else '%g' % b
        for eta in (5e-2, 1e-2):
            ep = tc_(g1, g2, b, eta * r1, None)[0]; ed = tc_(g1, g2, b, None, eta * r2)[0]; eb = tc_(g1, g2, b, eta * r1, eta * r2)[0]
            Q['MR_eta%g_b%s_gain_pct' % (eta, tag)] = 100 * (1 - eb / ep); Q['MR_eta%g_b%s_dau_over_par' % (eta, tag)] = ed / ep
        for d in (1e-2, 1e-3, 1e-4):
            ep = tc_(g1, g2, b, d, None)[0]; ed = tc_(g1, g2, b, None, d)[0]; eb = tc_(g1, g2, b, d, d)[0]
            Q['MA_d%g_b%s_gain_pct' % (d, tag)] = 100 * (1 - eb / ep); Q['MA_d%g_b%s_dau_over_par' % (d, tag)] = ed / ep
    for d in (1e-2, 1e-4):
        rat = [Q['MA_d%g_b%s_dau_over_par' % (d, t)] for t in ('5', '10', 'b1', '20', '30')]
        Q['MA_d%g_dau_over_par_min' % d], Q['MA_d%g_dau_over_par_max' % d] = min(rat), max(rat)
    Q['MA_dge1e-4_gain_pct_max'] = max(Q['MA_d%g_b%s_gain_pct' % (d, t)] for d in (1e-2, 1e-3, 1e-4) for t in ('5', '10', 'b1', '20', '30'))
    Q['MR_eta0.05_gain_pct_max'] = max(Q['MR_eta0.05_b%s_gain_pct' % t] for t in ('5', '10', 'b1', '20', '30'))
    Q['MR_eta0.01_gain_pct_bge20_max'] = max(Q['MR_eta0.01_b%s_gain_pct' % t] for t in ('20', '30'))
    log('channel comparison done (%.0fs)' % (time.time() - t0))

    # ---------------------------------------------------------------- 6. blind depth cost under MR (Fig. 2b), eta = 1 %
    wg = bc.wgrid([wR * (1 + np.linspace(-0.05, 0.05, 2001)), wR * (1 + np.linspace(-0.01, 0.01, 20001))])

    def edauR(bb, d):
        x = bb - bR; dws = -(A * x * np.conj(B)).real / abs(B) ** 2; sc = max(abs(x) * abs(A) / abs(B), 1e-15)
        wl = wR + dws + sc * np.concatenate([np.linspace(-20, 20, 401), np.logspace(1.3, 6, 100), -np.logspace(1.3, 6, 100)])
        ww = np.unique(np.concatenate([wg, wl[wl > 0]]))
        return float(b2.e_single(G_robin(bb, ww)[1], np.ones_like(ww), bc.prior(ww, 1, 1), 1.0, [d])[0])
    for eta in (1e-2, 5e-3, 1e-3):
        d = eta * Q['r_daughter_b1']
        eref = float(np.median([edauR(bR + s * xx, d) for xx in (2.0, 2.25, 2.5, 2.75, 3.0) for s in (-1, 1)]))
        e0 = edauR(bR, d); lev = eref + 0.5 * (Q['F_flux'] - eref)
        f = lambda xx: edauR(bR + xx, d) - lev
        try:
            wh = brentq(f, 1e-6, 2.9, xtol=1e-7) - brentq(f, -2.9, -1e-6, xtol=1e-7)
        except ValueError:
            wh = float('nan')
        Q['MR_blind_eta%g_e_b1' % eta] = e0; Q['MR_blind_eta%g_eref' % eta] = eref
        Q['MR_blind_eta%g_excess_pct' % eta] = 100 * (e0 / eref - 1); Q['MR_blind_eta%g_halfwidth_cm' % eta] = wh
    log('MR blind zone done (%.0fs)' % (time.time() - t0))

    # ---------------------------------------------------------------- 7. misspecification (Fig. 4, Prop. K), flux inlet
    om = w; T = np.ones_like(om, dtype=complex)

    def method(Gm, d):
        e, lam, _ = eopt_cvx(om, np.ones_like(om), [abs(Gm) ** 2], 1., [d], 1.)
        return e, lam[0] * np.conj(Gm) / (lam['prior'] * (1 + om ** 2) + lam[0] * abs(Gm) ** 2)
    Gt = G_robin(20., om)[0]
    for d in (1e-2, 1e-3, 1e-4, 1e-8):
        Q['fig4a_e0_d%g' % d] = method(Gt, d)[0]
        for key, Rf, kf in (('ep', 1.3, 1.0), ('em', 0.7, 1.0), ('ep_kRk', 1.3, 1.3), ('em_kRk', 0.7, 0.7)):
            Gm = G_robin(20., om, [R[0] * Rf, R[1]], [KAP[0] * kf, KAP[1]])[0]
            Q['fig4a_%s_d%g' % (key, d)] = worst_case_linear(om, T, Gt, method(Gm, d)[1], 1., d, 1.)[0]
    for k1 in (0.01, 0.05, 0.1, 0.15):
        Gt_ = G_robin(20., om, R, [k1, 0.1])[0]
        for sg, f in (('+', 1.3), ('-', 0.7)):
            Gm = G_robin(20., om, R, [k1 * f, 0.1])[0]
            for d in (1e-4, 1e-8):
                Q['fig4b_Da%g_kap%s30_d%g_ratio' % (k1 * 20, sg, d)] = worst_case_linear(om, T, Gt_, method(Gm, d)[1], 1., d, 1.)[0] / method(Gt_, d)[0]
    Q['fig4b_Da1_max_effect_pct'] = 100 * max(abs(Q[k] - 1) for k in Q if k.startswith(('fig4b_Da0.2_', 'fig4b_Da1_')))
    Q['propK_max_change_pct'] = 100 * max(abs(Q['fig4a_%s_kRk_d%g' % (a, d)] / Q['fig4a_%s_d%g' % (a, d)] - 1) for a in ('ep', 'em') for d in (1e-2, 1e-4, 1e-8))
    # Dirichlet inlet, same parent-channel quantities (the text says the inlet changes them by about 1 %)
    GD = lambda Rv, kv: b2.gamma(20., om, D, V, Rv, kv, Y, 1.0)[0]
    Gt_D = GD(R, KAP); ch = []
    for d in (1e-2, 1e-4, 1e-8):
        ch.append(method(Gt_D, d)[0] / Q['fig4a_e0_d%g' % d] - 1)
        for key, Rf in (('ep', 1.3), ('em', 0.7)):
            ch.append(worst_case_linear(om, T, Gt_D, method(GD([R[0] * Rf, R[1]], KAP), d)[1], 1., d, 1.)[0] / Q['fig4a_%s_d%g' % (key, d)] - 1)
    Q['dirichlet_vs_flux_parent_max_change_pct'] = 100 * max(abs(c) for c in ch)
    log('misspecification done (%.0fs)' % (time.time() - t0))

    # ---------------------------------------------------------------- 8. diffusive test set (SM): Hoelder, Lipschitz, blind-depth gain
    pl_ = Params(a=0, D=[5, 5], v=[5, 5], phi=[1, 1], R=[[2, 1]] * 2, kap=[[.1, .5]] * 2, y=[1.], nu=0.8)
    om2 = freq_grid(-6, 4, 6000)
    g1_, g2_ = gamma2(50., om2, pl_); T40 = gamma2(40., om2, pl_)[0]
    Q['lipschitz_sup_T_over_G2'] = float(np.max(abs(T40) / np.maximum(abs(g2_), 1e-300)))
    for d in (1e-8, 1e-24):
        Q['lipschitz_e_over_delta_d%g' % d] = eopt_cvx(om2, abs(T40) ** 2, [abs(g2_) ** 2], 1., [d], 1., decades=80)[0] / d
    r = blind_one_layer(pl_)[0]; w0p, b1p = r['omega0'], r['depths'][0]
    Q['diffusive_blind_b1'] = b1p; Q['diffusive_floor'] = (1 + w0p ** 2) ** -0.5
    om3 = freq_grid(-5, 4, 6000, extra=[w0p * (1 + np.concatenate([-np.logspace(-13, -1, 400), [0], np.logspace(-13, -1, 400)]))])
    G1, G2 = gamma2(b1p, om3, pl_); T2 = np.ones_like(om3)
    for d in (1e-7, 1e-9):
        ep = eopt_cvx(om3, T2, [abs(G1) ** 2], 1., [d], 1.)[0]; ed = eopt_cvx(om3, T2, [abs(G2) ** 2], 1., [d], 1.)[0]
        epd = eopt_cvx(om3, T2, [abs(G1) ** 2, abs(G2) ** 2], 1., [d, d], 1.)[0]
        Q['diffusive_blind_both_d%g' % d] = epd; Q['diffusive_blind_gain_pct_d%g' % d] = 100 * (1 - epd / min(ep, ed))
    # Hoelder exponents (certified envelope values; as scripts/rates_and_blind_zone.py part 1)
    ws = np.unique(np.concatenate([[0.0], np.logspace(-4, 5, 4000)]))
    wf = np.unique(np.concatenate([ws, 0.5 * (ws[1:] + ws[:-1]), 0.25 * (3 * ws[1:] + ws[:-1]), 0.25 * (ws[1:] + 3 * ws[:-1])]))
    pws, pwf = bc.prior(ws, 1, 1), bc.prior(wf, 1, 1)
    Dp, vp, Rp, kp = 5.0, 5.0, [2.0, 1.0], [0.1, 0.5]
    g = b2.gamma(50.0, ws, Dp, vp, Rp, kp, 1.0, 0.8); gf = b2.gamma(50.0, wf, Dp, vp, Rp, kp, 1.0, 0.8)

    def cert_single(Gc, Tc, Gfc, Tfc, d):
        Aa, TT = np.abs(Gc) ** 2, np.abs(Tc) ** 2
        lo = float(b2.e_single(Gc, Tc, pws, 1.0, [d])[0])
        Vf = lambda u: max(np.max((TT - np.exp(u) * Aa) / pws), 0.0) + np.exp(u) * d * d
        val, u = bc.golden(Vf, -60, 2 * np.log(1 / d) + 40, n0=81, it=90); l1 = np.exp(u)
        l0 = max(np.max((TT - l1 * Aa) / pws), 0.0)
        # (a) keep l1, raise l0 to cover the refined grid; (b) scale (l0, l1) by max_refined |T|^2 / Lambda
        l0f = max(np.max((np.abs(Tfc) ** 2 - l1 * np.abs(Gfc) ** 2) / pwf), 0.0)
        Lam = l0 * pwf + l1 * np.abs(Gfc) ** 2
        with np.errstate(divide='ignore', invalid='ignore'):
            rat = np.where(np.abs(Tfc) > 0, np.abs(Tfc) ** 2 / Lam, 0.0)
        return lo, min(np.sqrt(l0f + l1 * d * d), np.sqrt(max(1.0, np.nanmax(rat)) * (l0 + l1 * d * d)))
    DL = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14, 1e-16, 1e-20, 1e-24]
    for x0 in (25.0, 40.0):
        Tc = b2.gamma(x0, ws, Dp, vp, Rp, kp, 1.0, 0.8)[0]; Tfc = b2.gamma(x0, wf, Dp, vp, Rp, kp, 1.0, 0.8)[0]
        for ch, lab in ((0, 'par'), (1, 'dau')):
            c = [cert_single(g[ch], Tc, gf[ch], Tfc, d) for d in DL]
            for i in range(1, len(DL)):
                # certified range of the local exponent ln(e_prev/e)/ln(d_prev/d), stored at the smaller delta
                k = 'holder_x%g_%s_d%g' % (x0, lab, DL[i]); L = np.log(DL[i - 1] / DL[i])
                Q[k + '_lo'] = np.log(c[i - 1][0] / c[i][1]) / L; Q[k + '_hi'] = np.log(c[i - 1][1] / c[i][0]) / L
            if x0 == 40.0 and lab == 'dau':
                Q['lipschitz_cert_low'] = min(cc[0] / d for cc, d in zip(c[3:], DL[3:]))
                Q['lipschitz_cert_up'] = max(cc[1] / d for cc, d in zip(c[3:], DL[3:]))
    # two-layer diffusion-dominated set: e1/e2 ratios (rate theorem / Fig. 5 text)
    dd = Params(a=4., D=[2., 4.], v=[.5, .4 * .5 / .3], phi=[.4, .3], R=[[3, 1.2], [2, 1]], kap=[[.05, .3], [.01, .1]], y=[1.], nu=1.0)
    om4 = freq_grid(-5, 6, 8000); G1, G2 = gamma2(8., om4, dd); T2 = np.ones_like(om4)
    th1, th2 = theta_star(dd, 8., 0)[0], theta_star(dd, 8., 1)[0]
    Q['twolayer_asym_ratio'] = (th1 / th2) ** 2
    ratios30 = []
    for nu in (1.0, 0.8):
        p_ = dd.scaled(nu=nu); G1, G2 = gamma2(8., om4, p_); t1, t2 = theta_star(p_, 8., 0)[0], theta_star(p_, 8., 1)[0]
        for d in ((1e-8, 1e-16, 1e-30) if nu == 1.0 else (1e-30,)):
            e1 = eopt_cvx(om4, T2, [abs(G1) ** 2], 1., [d], 1., decades=80)[0]; e2 = eopt_cvx(om4, T2, [abs(G2) ** 2], 1., [d], 1., decades=80)[0]
            asy = lambda th: (np.cos(nu * np.pi / 4) * th / np.log(1 / d)) ** (2 / nu)
            if nu == 1.0:
                Q['twolayer_e1_over_e2_d%g' % d] = e1 / e2
                Q['twolayer_e1_over_asym_d%g' % d] = e1 / asy(t1); Q['twolayer_e2_over_asym_d%g' % d] = e2 / asy(t2)
            if d == 1e-30:
                ratios30 += [e1 / asy(t1), e2 / asy(t2)]
    Q['twolayer_over_asym_d1e-30_min'], Q['twolayer_over_asym_d1e-30_max'] = min(ratios30), max(ratios30)
    log('SM checks done (%.0fs)' % (time.time() - t0))

    Q = {k: float(v) for k, v in Q.items()}
    os.makedirs(out_dir, exist_ok=True)
    json.dump(Q, open(os.path.join(out_dir, 'paper_quick.json'), 'w'), indent=1, sort_keys=True)
    log('paper_quick: %d numbers in %.0fs' % (len(Q), time.time() - t0))
    return Q
