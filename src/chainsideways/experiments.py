"""Experiments E1-E8 (E5-E7 partly stubs).  Each function returns a dict of results and writes
text/JSON/figures into `outdir`.  All randomness uses fixed seeds (none needed so far)."""
import json, os, time
import numpy as np
import mpmath as mp

from .model import Params, ex_twolayer_A, s_of_omega, kappa_hf
from .symbol_mp import Gamma, Gamma_brute, mu_minus
from .symbol_np import gamma2
from .paths import theta_star, lead_coeffs_m2
from .recovery import eopt, eopt_cvx, pair_check, freq_grid, certify, contact_points
from .blind import blind_one_layer, blind_two_layer, sign_condition, delta_layer
from .timedomain import solve_fv_l1, fourier_reference
from . import chains

OI = {"parent": "#0072B2", "daughter": "#D55E00", "both": "#009E73", "black": "#000000", "grey": "#999999"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    return plt


def _conv(o):
    if isinstance(o, (complex, np.complexfloating)):
        return [float(o.real), float(o.imag)]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if np.isscalar(o):
        return float(o)
    return str(o)


def _dump(outdir, name, obj):
    def fix(x):
        if isinstance(x, dict):
            return {str(k): fix(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [fix(v) for v in x]
        if isinstance(x, (complex, np.complexfloating)):
            return [float(x.real), float(x.imag)]
        if isinstance(x, np.generic):
            return x.item()
        return x
    with open(os.path.join(outdir, name + ".json"), "w") as fh:
        json.dump(fix(obj), fh, indent=1, default=_conv)


# =============================================================== E1 verification
def e1(outdir, quick=True):
    res = {}
    # (a) stable matrix-function form vs brute-force expm, m = 3, two layers
    pr = ex_twolayer_A(); pr.R = [[3, 1.5, 1.2], [2, 1.2, 1.1]]; pr.kap = [[0.06, 0.015, 0.006], [0.02, 0.006, 0.0022]]
    pr.y = [1.0, 0.8]
    rows = []
    for w in [0, 0.05, 0.3, 1, 3]:
        G = Gamma(20, w, pr, dps=40); Gb = Gamma_brute(20, w, pr, dps=80)
        rows.append([w] + [float(abs(G[i] - Gb[i]) / abs(Gb[i])) for i in range(3)])
    res["matfun_vs_expm_m3"] = rows
    # (b) numpy (double) vs mpmath, m = 2
    rows = []
    for p in [ex_twolayer_A(), chains.nitrification(1.0), chains.nitrification(0.8), chains.atrazine_dea(0.9),
              chains.topsoil_over_nitrification(0.8)]:
        om = np.array([0, 1e-3, 0.05, 0.3, 1, 3, 10])
        b = max(20.0, p.a + 10)
        g1, g2 = gamma2(b, om, p)
        err = 0.0
        for k, w in enumerate(om):
            G = Gamma(b, w, p)
            err = max(err, float(abs(complex(G[0]) - g1[k]) / abs(G[0])), float(abs(complex(G[1]) - g2[k]) / abs(G[1])))
        rows.append([p.name, err])
    res["numpy_vs_mp"] = rows
    # (c) confluent case (R and kap equal per layer) vs perturbed
    p = ex_twolayer_A(); p.R = [[2, 2], [1.5, 1.5]]; p.kap = [[0.04, 0.04], [0.02, 0.02]]
    q = ex_twolayer_A(); q.R = [[2, 2 * (1 + 1e-12)], [1.5, 1.5 * (1 + 1e-12)]]; q.kap = p.kap
    res["confluent_rel_diff"] = [float(abs(Gamma(20, w, p)[1] - Gamma(20, w, q)[1]) / abs(Gamma(20, w, p)[1])) for w in [0.0, 0.5, 5.0]]
    # (d) time domain FV + L1 vs Fourier inversion
    pr = ex_twolayer_A()
    T0 = 10.0
    f = lambda t: np.where((t > 0) & (t < T0), np.sin(np.pi * t / T0) ** 2, 0.0)
    b, T = 20.0, 150.0
    tr, cr = fourier_reference(pr, f, b, T, 0.01, lambda bb, om: gamma2(bb, om, pr), pad=64)
    levels = [(0.2, 0.2), (0.1, 0.1)] + ([] if quick else [(0.05, 0.05)])
    rows = []
    for h, dt in levels:
        t, C = solve_fv_l1(pr, f, X=80.0, h=h, T=T, dt=dt, probes=[b])
        step = int(round(dt / 0.01))
        rows.append([h, dt] + [float(np.max(np.abs(C[i][0] - cr[i][::step])) / np.max(np.abs(cr[i]))) for i in range(2)])
    res["fv_l1_vs_fourier"] = rows
    # (e) optimal-recovery solvers: convex elimination vs HiGHS LP vs 2-atom primal brute force
    p = chains.nitrification(1.0)
    om = freq_grid(-4, 2, 400)
    rows = []
    for b in [10.0, 25.0]:
        T2, g1, g2 = _channels(p, b, 0.0, om)
        for d in [1e-2, 1e-4, 1e-6]:
            rows.append({"b": b, "delta": d,
                         "cvx_d": eopt_cvx(om, T2, [g2], 1.0, [d], 1.0)[0], "lp_d": eopt(om, T2, [g2], 1.0, [d], 1.0)[0],
                         "pair_d": pair_check(om, T2, g2, 1.0, d, 1.0),
                         "cvx_pd": eopt_cvx(om, T2, [g1, g2], 1.0, [d, d], 1.0)[0], "lp_pd": eopt(om, T2, [g1, g2], 1.0, [d, d], 1.0)[0]})
    res["solver_crosscheck"] = rows
    _dump(outdir, "E1", res)
    return res


# =============================================================== E2 fastest path
def _cases():
    t1 = 10 / np.sqrt(2); t2 = 10 / np.sqrt(5)
    R22tie = ((t1 + t2) / t2) ** 2
    return {"A": ([3, 1.5], [2, 1.2]), "B": ([1.5, 3], [1.2, 2]), "C": ([4, 1], [1, 4]), "D": ([1, 4], [4, 1]),
            "E_tie": ([4, 1], [1, R22tie])}


def e2(outdir, quick=True):
    res = {}
    ws = [1e2, 1e3, 1e4, 1e5] + ([] if quick else [1e6])
    for nm, (R1, R2) in _cases().items():
        pr = ex_twolayer_A(); pr.R = [R1, R2]; x = 20.0
        th, arg, vals = theta_star(pr, x, 1)
        th1 = theta_star(pr, x, 0)[0]
        lc = lead_coeffs_m2(pr)
        c0sum = sum(lc[p] for p in arg)
        rows = []
        prev = None
        for w in ws:
            G = Gamma(x, w, pr, dps=40)
            s = mp.mpc(0, w) ** pr.nu
            # exact sum over minimal paths of c0/s * exp(a mu1(p_r) + L mu2(p_r'))
            pred = 0
            for (r, rp) in arg:
                P1 = pr.R[0][r] * s + pr.kap[0][r]; P2 = pr.R[1][rp] * s + pr.kap[1][rp]
                pred += lc[(r, rp)] / s * mp.exp(pr.a * mu_minus(pr.D[0], pr.v[0])(P1) + (x - pr.a) * mu_minus(pr.D[1], pr.v[1])(P2))
            kap = float(kappa_hf(w, pr.nu, pr.tau))
            l1 = float(-mp.log(abs(G[0]))); l2 = float(-mp.log(abs(G[1])))
            row = {"omega": w, "ratio2": complex(G[1] / pred), "kappa": kap, "mlog1": l1, "mlog2": l2}
            if prev is not None:
                row["slope1"] = (l1 - prev["mlog1"]) / (kap - prev["kappa"])
                row["slope2"] = (l2 - prev["mlog2"] - pr.nu * np.log(w / prev["omega"])) / (kap - prev["kappa"])   # remove ln|s|
            rows.append(row); prev = row
        res[nm] = {"theta1": th1, "theta2*": th, "argmin": [list(a) for a in arg], "paths": {str(k): v for k, v in vals.items()},
                   "c0": {str(k): lc[k] for k in [(0, 0), (1, 1), (0, 1)]}, "c0sum_min": c0sum, "rows": rows}
    # path map over (R_d/R_p in layer 1, R_d/R_p in layer 2), R_p = 2 in both layers
    rr = np.exp(np.linspace(np.log(0.25), np.log(4), 61))
    M = np.zeros((len(rr), len(rr)), dtype=int)
    for i, r1 in enumerate(rr):
        for j, r2 in enumerate(rr):
            pr = ex_twolayer_A(); pr.R = [[2, 2 * r1], [2, 2 * r2]]
            th, arg, vals = theta_star(pr, 20.0, 1)
            code = {(0, 0): 0, (0, 1): 1, (1, 1): 2}
            M[i, j] = 3 if len(arg) > 1 else code[arg[0]]
    res["pathmap_ratios"] = rr.tolist(); res["pathmap"] = M.tolist()
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    from matplotlib.colors import ListedColormap
    cm = ListedColormap([OI["parent"], OI["both"], OI["daughter"], OI["black"]])
    ax.pcolormesh(rr, rr, M.T, cmap=cm, vmin=-0.5, vmax=3.5, shading="nearest")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$R_{d}/R_{p}$ in layer 1"); ax.set_ylabel(r"$R_{d}/R_{p}$ in layer 2")
    for txt, xy, c in [("parent all the way (1,1)", (0.3, 2.6), "white"), ("convert at inlet (2,2)", (0.3, 0.3), "white"),
                       ("convert at interface (1,2)", (1.3, 0.3), "white")]:
        ax.text(*xy, txt, color=c, fontsize=7)
    ax.set_title("Fastest path for the daughter channel (a=10, b=20)", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "E2_pathmap.pdf")); fig.savefig(os.path.join(outdir, "E2_pathmap.png"), dpi=150)
    plt.close(fig)
    _dump(outdir, "E2", res)
    return res


# =============================================================== E3 phase diagram
def _channels(pr, b, x0, om):
    G1, G2 = gamma2(b, om, pr)
    T = np.ones_like(om, dtype=complex) if x0 == 0 else gamma2(x0, om, pr)[0]
    return abs(T) ** 2, abs(G1) ** 2, abs(G2) ** 2


def phase(pr, bs, ds, target="boundary", beta=1.0, E=1.0, om=None, tc=1.0):
    om = freq_grid(-5, 3, 1500) if om is None else om
    out = {"b": list(bs), "delta": list(ds), "e_p": [], "e_d": [], "e_pd": [], "best": [], "shares": []}
    for b in bs:
        x0 = 0.0 if target == "boundary" else b / 2
        T2, g1, g2 = _channels(pr, b, x0, om)
        rp, rd, rpd, best, sh = [], [], [], [], []
        for d in ds:
            ep = eopt_cvx(om, T2, [g1], E, [d], beta, tc=tc)[0]
            ed = eopt_cvx(om, T2, [g2], E, [d], beta, tc=tc)[0]
            epd, lam, x = eopt_cvx(om, T2, [g1, g2], E, [d, d], beta, tc=tc)
            assert epd <= min(ep, ed) * (1 + 1e-6), (b, d, ep, ed, epd)
            rp.append(ep); rd.append(ed); rpd.append(epd); sh.append(list(x))
            best.append("both" if epd < 0.99 * min(ep, ed) else ("parent" if ep <= ed else "daughter"))
        out["e_p"].append(rp); out["e_d"].append(rd); out["e_pd"].append(rpd); out["best"].append(best); out["shares"].append(sh)
    return out


def e3(outdir, quick=True):
    res = {}
    # (name, params, depths, tc = prior time scale in model time units)
    specs = [("nitrification_nu1", chains.nitrification(1.0), np.linspace(2, 60, 12 if quick else 30), 1.0),
             ("nitrification_nu0.8", chains.nitrification(0.8), np.linspace(2, 60, 12 if quick else 30), 1.0),
             ("quezada_T4", chains.quezada_chain(1.0), np.linspace(10, 600, 12 if quick else 30), 100.0),
             ("atrazine_DEA_nu0.9", chains.atrazine_dea(0.9), np.linspace(5, 150, 12 if quick else 30), 10.0)]
    ds = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6] + ([] if quick else [1e-8, 1e-10])
    plt = _plt()
    for target in ["boundary", "interior"]:
        fig, axs = plt.subplots(1, len(specs), figsize=(7.2, 2.3), sharey=True)
        for ax, (nm, pr, bs, tc) in zip(axs, specs):
            t0 = time.time()
            out = phase(pr, bs, ds, target, tc=tc, om=freq_grid(-5, 3, 1500) / tc)
            out["tc"] = tc
            out["time_s"] = time.time() - t0
            res[f"{nm}_{target}"] = out
            code = {"parent": 0, "both": 1, "daughter": 2}
            M = np.array([[code[c] for c in row] for row in out["best"]], dtype=float)
            emin = np.minimum(np.array(out["e_p"]), np.array(out["e_d"]))
            M[emin >= 0.9] = np.nan
            from matplotlib.colors import ListedColormap
            cm = ListedColormap([OI["parent"], OI["both"], OI["daughter"]]); cm.set_bad("#DDDDDD")
            ax.pcolormesh(bs, np.log10(ds), M.T, cmap=cm, vmin=-0.5, vmax=2.5, shading="nearest")
            ax.set_title(nm.replace("_", " "), fontsize=7); ax.set_xlabel("sensor depth b")
        axs[0].set_ylabel(r"$\log_{10}\delta$")
        fig.suptitle(f"E3 optimal channel ({target} target): blue parent, orange daughter, green both, grey e>=0.9E", fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(outdir, f"E3_phase_{target}.pdf")); fig.savefig(os.path.join(outdir, f"E3_phase_{target}.png"), dpi=150)
        plt.close(fig)
    _dump(outdir, "E3", res)
    return res


# =============================================================== E4 blind depths
def e4(outdir, quick=True):
    res = {}
    for nm, pr in [("nitrification_nu1", chains.nitrification(1.0)), ("nitrification_nu0.8", chains.nitrification(0.8)),
                   ("atrazine_DEA_nu0.9", chains.atrazine_dea(0.9)), ("atrazine_DEA_nu1", chains.atrazine_dea(1.0)),
                   ("quezada_T4", chains.quezada_chain(1.0))]:
        bl = blind_one_layer(pr)
        entry = {"sign": sign_condition(pr), "roots": bl}
        for r in bl:
            G = Gamma(r["depths"][0], r["omega0"], pr, dps=50)
            r["absG2_mp"] = float(abs(G[1])); r["absG1_mp"] = float(abs(G[0]))
        # LP at the first blind depth: daughter-only floor vs both
        if bl:
            w0 = bl[0]["omega0"]; b1 = bl[0]["depths"][0]
            om = freq_grid(-5, 3, 2000, extra=[w0 + np.linspace(-0.05, 0.05, 2001) * w0])
            T2, g1, g2 = _channels(pr, b1, 0.0, om)
            rows = []
            omf = freq_grid(-5, 3, 20000, extra=[w0 * (1 + np.concatenate([-np.logspace(-13, -1, 600), [0.0], np.logspace(-13, -1, 600)]))])
            T2f, g1f, g2f = _channels(pr, b1, 0.0, omf)
            for d in [1e-3, 1e-5, 1e-7, 1e-9]:
                ep, lp, _ = eopt_cvx(om, T2, [g1], 1.0, [d], 1.0); ed, ld, _ = eopt_cvx(om, T2, [g2], 1.0, [d], 1.0)
                epd, lpd, _ = eopt_cvx(om, T2, [g1, g2], 1.0, [d, d], 1.0)
                rows.append({"delta": d, "e_p": ep, "e_d": ed, "e_pd": epd, "gain_%": 100 * (1 - epd / min(ep, ed)),
                             "floor": (1 + w0 ** 2) ** -0.5,
                             "cert_p": certify(omf, T2f, [g1f], 1.0, [d], 1.0, lp, ep),
                             "cert_d": certify(omf, T2f, [g2f], 1.0, [d], 1.0, ld, ed),
                             "cert_pd": certify(omf, T2f, [g1f, g2f], 1.0, [d, d], 1.0, lpd, epd)})
            entry["lp_at_b1"] = rows
            # near-blind band: daughter-only error vs b around b1
            bb = b1 * (1 + np.linspace(-0.1, 0.1, 9 if quick else 21))
            band = []
            for b in bb:
                T2, g1, g2 = _channels(pr, b, 0.0, om)
                band.append([b] + [eopt_cvx(om, T2, [g2], 1.0, [d], 1.0)[0] for d in [1e-5, 1e-7, 1e-9]])
            entry["band"] = band
        res[nm] = entry
    # necessity of the sign condition: random one-layer sets with (R1-R2)(k2-k1) <= 0 -> no sign change of Re Delta
    rng = np.random.default_rng(11)
    viol = 0; tested = 0
    for _ in range(200 if quick else 2000):
        R = rng.uniform(1, 6, 2); k = rng.uniform(1e-3, 1, 2)
        if (R[0] - R[1]) * (k[1] - k[0]) > 0:
            k = k[::-1]
        pr = Params(a=0.0, D=[rng.uniform(0.1, 10)] * 2, v=[rng.uniform(0.1, 5)] * 2, phi=[1, 1], R=[list(R)] * 2, kap=[list(k)] * 2,
                    y=[1.0], nu=rng.uniform(0.3, 1.0))
        tested += 1
        if blind_one_layer(pr, n=1500):
            viol += 1
    res["necessity_scan"] = {"tested": tested, "with_root": viol}
    # two-layer
    for nu in [1.0, 0.8]:
        pr = chains.topsoil_over_nitrification(nu)
        rr = blind_two_layer(pr)
        for r in rr[:6]:
            G = Gamma(r["b"], r["omega"], pr, dps=60); r["absG2_mp"] = float(abs(G[1]))
        res[f"twolayer_nu{nu}"] = {"layer2_omega0": blind_one_layer(pr)[0]["omega0"], "roots": rr[:12]}
    # two-layer with sign condition only in layer 1 (layer 2 = Quezada-like ordering)
    pr = Params(a=10.0, D=[0.18, 0.18], v=[1, 1], phi=[1, 1], R=[[2.0, 1.0], [2.0, 1.0]], kap=[[0.01, 0.1], [0.1, 0.01]],
                y=[1.0], nu=1.0, name="sign_only_layer1")
    rr = blind_two_layer(pr)
    res["sign_only_layer1"] = {"n_roots": len(rr), "roots": rr[:6]}
    # heat map |Gamma_2(b, w)| for nitrification nu=1
    pr = chains.nitrification(1.0)
    bs = np.linspace(2, 50, 200); ws = np.logspace(-2, 0.5, 200)
    H = np.array([np.log10(np.abs(gamma2(b, ws, pr)[1]) + 1e-300) for b in bs])
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    pc = ax.pcolormesh(ws, bs, np.maximum(H, -8), cmap="Greys_r", shading="nearest")
    fig.colorbar(pc, ax=ax, label=r"$\log_{10}|\Gamma_2(b,\omega)|$")
    for r in res["nitrification_nu1"]["roots"]:
        for d in r["depths"]:
            ax.plot([r["omega0"]], [d], "o", ms=5, mfc="none", mec=OI["daughter"], mew=1.5)
    ax.set_xscale("log"); ax.set_xlabel(r"$\omega$ (rad/h)"); ax.set_ylabel("b (cm)")
    ax.set_title("Blind depths, nitrification (vG 1985), nu=1", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "E4_blind.pdf")); fig.savefig(os.path.join(outdir, "E4_blind.png"), dpi=150)
    plt.close(fig)
    _dump(outdir, "E4", res)
    return res


# =============================================================== E5 identifiability (partial)
def _rho1(om, pr, b, th):
    """one-layer rho with theta = (kap1, kap2, y)."""
    p = Params(a=0.0, D=pr.D, v=pr.v, phi=pr.phi, R=pr.R, kap=[[th[0], th[1]]] * 2, y=[th[2]], nu=pr.nu, tau=pr.tau)
    G1, G2 = gamma2(b, om, p)
    return G2 / G1


def e5(outdir, quick=True):
    """identifiability proposition(iii) s_min vs Da, (iv) flip-flop breaking, (vii) analytic uniqueness check.
    Confidence intervals are computed by scripts/identifiability_ci.py."""
    res = {}
    base = Params(a=0.0, D=[5.0, 5.0], v=[5.0, 5.0], phi=[1, 1], R=[[3.0, 1.5]] * 2, kap=[[3 * 0.0116, 1.5 * 0.0139]] * 2,
                  y=[0.5], nu=0.8)
    th0 = np.array([base.kap[0][0], base.kap[0][1], base.y[0]])
    om = np.logspace(-4, 0, 200)
    rows = []
    for b in [5, 10, 25, 50, 100, 200, 400, 800]:
        J = []
        for j in range(3):
            h = 1e-4; t1 = th0.copy(); t1[j] *= 1 + h; t2 = th0.copy(); t2[j] *= 1 - h
            dl = (np.log(_rho1(om, base, b, t1)) - np.log(_rho1(om, base, b, t2))) / (2 * h)
            J.append(np.concatenate([dl.real, dl.imag]))
        J = np.array(J).T / np.sqrt(len(om))
        s = np.linalg.svd(J, compute_uv=False)
        rows.append({"b": b, "Da1": th0[0] * b / base.v[0], "s": s.tolist()})
    res["svd_vs_Da_varying_b"] = rows
    rows = []
    for f in [0.01, 0.03, 0.1, 0.3, 1, 3, 10]:      # identifiability proposition(iii): kappa -> 0 at FIXED b (the proved limit)
        th = np.array([th0[0] * f, th0[1] * f, th0[2]]); J = []
        for j in range(3):
            h = 1e-4; t1 = th.copy(); t1[j] *= 1 + h; t2 = th.copy(); t2[j] *= 1 - h
            dl = (np.log(_rho1(om, base, 50.0, t1)) - np.log(_rho1(om, base, 50.0, t2))) / (2 * h)
            J.append(np.concatenate([dl.real, dl.imag]))
        sv = np.linalg.svd(np.array(J).T / np.sqrt(len(om)), compute_uv=False)
        rows.append({"kappa_scale": f, "Da1": th[0] * 50.0 / base.v[0], "s": sv.tolist()})
    res["svd_vs_Da_fixed_b50"] = rows
    # flip-flop pair for R1 = R2
    pr = Params(a=0.0, D=[5.0, 5.0], v=[5.0, 5.0], phi=[1, 1], R=[[2.0, 2.0]] * 2, kap=[[0.02, 0.1]] * 2, y=[0.5], nu=0.8)
    ff = np.array([0.1, 0.02, 0.5 * 0.02 / 0.1])
    r0 = _rho1(om, pr, 50.0, np.array([0.02, 0.1, 0.5])); r1 = _rho1(om, pr, 50.0, ff)
    res["flipflop_maxlogratio"] = float(np.max(np.abs(np.log(r1 / r0))))
    res["flipflop_logratio_at_0"] = float(np.abs(np.log(r1[0] / r0[0])))
    _dump(outdir, "E5", res)
    return res


# =============================================================== E6 misspecification (partial)
def worst_case_linear(om, T, G, alpha, E, delta, beta):
    """exact worst-case error of the multiplier method alpha (single channel), worst-case lemma:
       e~^2 = min { l0 E^2 + l1 delta^2 : |M|^2/(l0 w^2) + |N|^2/l1 <= 1 for all om },  M = T - alpha G, N = alpha.
    For l1 > max|N|^2 the best l0 = max |M|^2 / (w^2 (1 - |N|^2/l1)); 1-D convex search in log l1.
    Also returns the elementary bounds  sup(E|M|/w + delta|N|) <= e~ <= E sup|M|/w + delta sup|N|."""
    w2 = (1 + om ** 2) ** beta
    M2 = np.abs(T - alpha * G) ** 2; N2 = np.abs(alpha) ** 2
    n2max = float(np.max(N2))
    lo_b = float(np.max(E * np.sqrt(M2 / w2) + delta * np.sqrt(N2)))
    up_b = float(E * np.max(np.sqrt(M2 / w2)) + delta * np.sqrt(n2max))
    if n2max == 0:
        return lo_b, lo_b, up_b
    from .recovery import _scan_min
    def f(u):
        l1 = n2max * (1 + np.exp(u))
        l0 = float(np.max(M2 / (w2 * (1 - N2 / l1))))
        return l0 * E ** 2 + l1 * delta ** 2
    u, fu = _scan_min(f, -40, 40, n=161)
    return float(np.sqrt(fu)), lo_b, up_b


def e6(outdir, quick=True):
    """misspecification theorem checks (parent channel, boundary target): exact worst case of the theta~-optimal method under truth theta.
    Tempered operator, species-dependent orders and omitted species: scripts/misspecification.py."""
    res = {}
    pr = chains.nitrification(0.8)
    b = 20.0; E = 1.0; beta = 1.0
    om = freq_grid(-5, 3, 2000)
    T = np.ones_like(om, dtype=complex)
    Gt = gamma2(b, om, pr)[0]
    def method(p, d):
        G = gamma2(b, om, p)[0]
        e, lam, _ = eopt_cvx(om, np.abs(T) ** 2, [np.abs(G) ** 2], E, [d], beta)
        w2 = (1 + om ** 2) ** beta
        alpha = T * lam[0] * np.conj(G) / (lam["prior"] * w2 + lam[0] * np.abs(G) ** 2)
        return e, alpha
    rows = []
    for d in [1e-2, 1e-4, 1e-6, 1e-8]:
        e_true, a_true = method(pr, d)
        row = {"delta": d, "e_opt": e_true, "worst_true_method": worst_case_linear(om, T, Gt, a_true, E, d, beta)[0]}
        for lab, kw in [("kap+30%", dict(kap=[[pr.kap[0][0] * 1.3, pr.kap[0][1]]] * 2)),
                        ("kap-30%", dict(kap=[[pr.kap[0][0] * 0.7, pr.kap[0][1]]] * 2)),
                        ("R+30%", dict(R=[[pr.R[0][0] * 1.3, pr.R[0][1]]] * 2)),
                        ("R-30%", dict(R=[[pr.R[0][0] * 0.7, pr.R[0][1]]] * 2))]:
            pt = pr.scaled(**kw)
            _, a_m = method(pt, d)
            row[lab], row[lab + "_lowbnd"], row[lab + "_upbnd"] = worst_case_linear(om, T, Gt, a_m, E, d, beta)
            eps = Gt / gamma2(b, om, pt)[0] - 1
            row[lab + "_Binf"] = float(np.nanmax(np.where(np.isfinite(eps), np.abs(eps), np.nan) / np.sqrt(1 + om ** 2)))
        rows.append(row)
    res["nitrif_nu0.8_b20"] = rows
    res["Da1"] = pr.kap[0][0] * b / pr.v[0]
    # Da sweep (kap1 scaled, hypothetical), parent channel, nu = 1, b = 20
    def wc(ptrue, pmodel, bb, ch, d):
        Gt_ = gamma2(bb, om, ptrue)[ch]; G = gamma2(bb, om, pmodel)[ch]
        e, lam, _ = eopt_cvx(om, np.abs(T) ** 2, [np.abs(G) ** 2], E, [d], beta)
        alpha = T * lam[0] * np.conj(G) / (lam["prior"] * (1 + om ** 2) ** beta + lam[0] * np.abs(G) ** 2)
        with np.errstate(all="ignore"):
            eps = Gt_ / G - 1
        binf = float(np.nanmax(np.where(np.isfinite(eps), np.abs(eps), np.nan) / np.sqrt(1 + om ** 2)))
        return e, worst_case_linear(om, T, Gt_, alpha, E, d, beta)[0], binf
    sweep = []
    for k1 in [0.01, 0.05, 0.1, 0.15]:
        p0 = chains.nitrification(1.0).scaled(kap=[[k1, 0.1]] * 2)
        for lab, f in [("kap1+30%", 1.3), ("kap1-30%", 0.7)]:
            pm = p0.scaled(kap=[[k1 * f, 0.1]] * 2)
            for d in [1e-4, 1e-8]:
                e_true = wc(p0, p0, 20.0, 0, d)[0]
                _, et, binf = wc(p0, pm, 20.0, 0, d)
                sweep.append({"Da1": k1 * 20.0, "pert": lab, "delta": d, "e_opt": e_true, "e_mis": et, "Binf": binf})
    res["Da_sweep_parent_nu1_b20"] = sweep
    # daughter channel, nitrification nu = 1, b = 10
    p0 = chains.nitrification(1.0); dch = []
    for lab, pm in [("kap1+30%", p0.scaled(kap=[[0.013, 0.1]] * 2)), ("kap2+30%", p0.scaled(kap=[[0.01, 0.13]] * 2)),
                    ("kap2-30%", p0.scaled(kap=[[0.01, 0.07]] * 2)), ("R1+30%", p0.scaled(R=[[2.6, 1.0]] * 2)),
                    ("R2+30%", p0.scaled(R=[[2.0, 1.3]] * 2)), ("R2-30%", p0.scaled(R=[[2.0, 0.7]] * 2)), ("y-30%", p0.scaled(y=[0.7]))]:
        for d in [1e-4, 1e-6, 1e-8]:
            e_true = wc(p0, p0, 10.0, 1, d)[0]
            _, et, binf = wc(p0, pm, 10.0, 1, d)
            dch.append({"pert": lab, "delta": d, "e_opt": e_true, "e_mis": et, "Binf": binf})
    res["daughter_nitrif_nu1_b10"] = dch
    _dump(outdir, "E6", res)
    return res


def e7(outdir, quick=True):
    """Quick mode records only a pointer; the semi-synthetic column is computed by scripts/semi_synthetic.py."""
    res = {"status": "see scripts/semi_synthetic.py"}
    _dump(outdir, "E7", res)
    return res


# =============================================================== E8 useful depth
def e8(outdir, quick=True):
    res = {}
    eta = 0.5; E = 1.0; beta = 1.0
    plt = _plt()
    specs = [("nitrification_nu1", chains.nitrification(1.0), np.linspace(0.5, 200, 400 if quick else 1600), "h"),
             ("atrazine_DEA_nu0.9", chains.atrazine_dea(0.9), np.linspace(1, 400, 400 if quick else 1600), "d")]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for ax, (nm, pr, bs, tu) in zip(axs, specs):
        ws = np.logspace(-3, 1, 60)
        G = np.array([np.abs(np.array(gamma2(b, ws, pr))) for b in bs])   # (nb, 2, nw)
        out = {}
        for d, ls in [(1e-3, "-"), (1e-6, "--")]:
            thr = d * np.sqrt(1 + ws ** 2) ** beta / (eta * E)
            for i, lab in [(0, "parent"), (1, "daughter")]:
                ok = G[:, i, :] >= thr[None, :]
                # first depth at which the criterion fails
                bmax = np.array([bs[np.argmin(ok[:, k])] if not ok[:, k].all() else bs[-1] for k in range(len(ws))])
                bmax[~ok[0, :]] = 0.0
                out[f"{lab}_delta{d:g}"] = bmax.tolist()
                ax.plot(ws, bmax, ls, color=OI[lab], lw=1.5, label=f"{lab}, δ={d:g}")
        out["omega"] = ws.tolist(); res[nm] = out
        ax.set_xscale("log"); ax.set_xlabel(f"ω (rad/{tu})"); ax.set_ylabel("b_max"); ax.set_title(nm.replace("_", " "), fontsize=8)
    axs[0].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "E8_bmax.pdf")); fig.savefig(os.path.join(outdir, "E8_bmax.png"), dpi=150)
    plt.close(fig)
    _dump(outdir, "E8", res)
    return res
