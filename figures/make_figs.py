"""Figures 1-5 of the paper. Cheap (< 1 min).  Run:  python figures/make_figs.py  (or run_all.py --figures).
Reads results/{quick,full}/ if present, else results_reference/; writes results/figures/fig1_schematic.{pdf,eps,png} ... fig5_pathmap.*,
and colour EPS + PDF into ../paper/figs (or $FIG_EPS_DIR) when that directory exists.
Colours: Okabe-Ito (parent #0072B2, daughter #D55E00, both #009E73); fonts Type 42.
"""
import os, pathlib, sys, json


def apply_figure_style(sizes=(9, 8, 7)):
    """Font sizes and spines; Type 42 fonts in PDF/PS output."""
    import matplotlib as mpl
    mpl.rcParams.update({"font.size": sizes[1], "axes.titlesize": sizes[0], "axes.labelsize": sizes[1],
                         "xtick.labelsize": sizes[2], "ytick.labelsize": sizes[2], "legend.fontsize": sizes[2],
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "legend.framealpha": 1.0, "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})


def panel_letter(ax, letter):
    ax.text(-0.12, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


check_figure = lambda *a, **k: None

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

ROOT = pathlib.Path(__file__).resolve().parents[1]
HERE = ROOT / "results" / "figures"; HERE.mkdir(parents=True, exist_ok=True)      # output directory
# colour EPS (and PDF) for the manuscript: <repo>/../paper/figs if it exists, or $FIG_EPS_DIR
EPSDIR = pathlib.Path(os.environ.get("FIG_EPS_DIR", ROOT.parent / "paper" / "figs"))


def save(fig, name):
    fig.savefig(HERE / (name + ".pdf")); fig.savefig(HERE / (name + ".png"), dpi=150)
    fig.savefig(HERE / (name + ".eps"), format="eps")
    if EPSDIR.is_dir():
        fig.savefig(EPSDIR / (name + ".eps"), format="eps"); fig.savefig(EPSDIR / (name + ".pdf"))
sys.path.insert(0, str(ROOT / "src" / "chainsideways" / "analysis"))


def _find(name, kind="full"):
    """results/<kind>/<name> if present (fresh run), else the stored output in results_reference/<kind>/."""
    for base in (ROOT / "results" / kind, ROOT / "results_reference" / kind):
        if (base / name).exists():
            return base / name
    raise FileNotFoundError(name)
from onelayer import gamma, e_single
import twochannel as bc

apply_figure_style(sizes=(9, 8, 7))
plt.rcParams["pdf.fonttype"] = 42
PAR, DAU, BOTH, GREY = "#0072B2", "#D55E00", "#009E73", "#6B6B6B"
W = 7.2

# ---------------------------------------------------------------- Fig 1: schematic
fig, ax = plt.subplots(figsize=(W, 2.7))
ax.set_xlim(0, 10); ax.set_ylim(-0.3, 4.3); ax.axis("off")
ax.add_patch(Rectangle((0.3, 2.3), 6.2, 1.3, fc="#E8E8E8", ec="k", lw=0.8))
ax.add_patch(Rectangle((6.5, 2.3), 3.2, 1.3, fc="#F7F7F7", ec="k", lw=0.8))
ax.text(3.4, 3.75, "layer 1, $0<x<a$: $D_1, v_1, \\varphi_1, R_{i,1}, \\kappa_{i,1}$", ha="center", fontsize=8)
ax.text(8.1, 3.75, "layer 2, $x>a$", ha="center", fontsize=8)
ax.plot([6.5, 6.5], [2.1, 3.8], "k--", lw=0.8); ax.text(6.5, 1.9, "$a$", ha="center", fontsize=8)
ax.add_patch(FancyArrowPatch((-0.05, 2.95), (0.3, 2.95), arrowstyle="-|>", mutation_scale=9, lw=1.0, color=PAR))
ax.text(0.05, 2.2, "unknown\ninlet $f(t)$", ha="left", va="top", fontsize=7, color=PAR)
ax.plot([8.4], [2.95], marker="v", ms=8, color="k"); ax.text(8.4, 2.5, "sensor at $x=b$", ha="center", va="top", fontsize=8)
ax.add_patch(FancyArrowPatch((0.6, 2.75), (9.4, 2.75), arrowstyle="-|>", mutation_scale=8, lw=0.6, color=GREY))
ax.text(4.9, 2.42, "flow $v$", fontsize=7, color=GREY, ha="center")
# chain
ax.text(1.6, 1.0, "parent $c_1$", ha="center", fontsize=9, color=PAR)
ax.text(5.0, 1.0, "daughter $c_2$", ha="center", fontsize=9, color=DAU)
ax.add_patch(FancyArrowPatch((2.5, 1.07), (4.0, 1.07), arrowstyle="-|>", mutation_scale=9, lw=1.0, color="k"))
ax.text(3.25, 1.25, "$y_1\\kappa_1$", ha="center", fontsize=8)
ax.add_patch(FancyArrowPatch((6.0, 1.07), (7.2, 1.07), arrowstyle="-|>", mutation_scale=9, lw=1.0, color="k"))
ax.text(7.8, 1.0, "$\\cdots$", ha="center", fontsize=9)
ax.text(1.6, 0.45, "retardation $R_1$, decay $\\kappa_1$", ha="center", fontsize=7, color=PAR)
ax.text(5.0, 0.45, "retardation $R_2$, decay $\\kappa_2$", ha="center", fontsize=7, color=DAU)
ax.text(5.0, -0.15, "data: $g_i\\approx c_i(b,\\cdot)$, $i\\in S\\subset\\{1,\\dots,m\\}$; goal: $f$ (or $c_j(x_0,\\cdot)$, $x_0<b$)", ha="center", fontsize=8)
save(fig, "fig1_schematic")
check_figure(fig, str(HERE / "fig1_schematic.pdf"), final_width_in=W, min_pt=7)
plt.close(fig)

# ---------------------------------------------------------------- Fig 2: blind depth (Robin, nu = 1)
D, v, R, kap, y = bc.D, bc.v, bc.R, bc.kap, bc.y
cl = json.load(open(_find("rates_and_blind_zone.json")))["mr_robin"]
bR, wR = cl["b1"], cl["w1"]
bs = np.linspace(4, 50, 461); ws = np.linspace(0.15, 0.9, 400)
M = np.array([np.abs(gamma(bb, ws, D, v, R, kap, y, 1.0, robin=True)[1]) for bb in bs])
G1 = np.array([np.abs(gamma(bb, ws, D, v, R, kap, y, 1.0, robin=True)[0]) for bb in bs])
Z = np.log10(M / G1)  # |Gamma_2/Gamma_1| = |rho|, removes the common attenuation
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.9), layout="constrained")
pc = a1.pcolormesh(bs, ws, Z.T, cmap="cividis", shading="auto", vmin=-4, vmax=-0.5, rasterized=True)
cb = fig.colorbar(pc, ax=a1, pad=0.02); cb.set_label(r"$\log_{10}|\Gamma_2/\Gamma_1|$")
for bn in (15.259, 30.650, 46.040):
    a1.plot([bn], [wR], marker="o", mfc="none", mec="w", ms=6, mew=1.2)
a1.set_xlabel("sensor depth $b$ (cm)"); a1.set_ylabel(r"frequency $\omega$ (h$^{-1}$)")
a1.text(17.0, 0.47, "zeros $b_n$", color="w", fontsize=7)
panel_letter(a1, "a")
wg = bc.wgrid([wR * (1 + np.linspace(-0.05, 0.05, 2001)), wR * (1 + np.linspace(-0.01, 0.01, 4001))])
def edau(bb, d):
    w = np.unique(np.concatenate([wg, wR * (1 + np.linspace(-2e-3, 2e-3, 801))]))
    return float(e_single(gamma(bb, w, D, v, R, kap, y, 1.0, robin=True)[1], np.ones_like(w), bc.prior(w, 1, 1), 1.0, [d])[0])
xs = np.linspace(-6, 6, 97)
styles = {0.05: ("-.", "5 %"), 0.01: ("-", "1 %"), 0.001: ("--", "0.1 %")}
for eta, (ls, lab) in styles.items():
    d = eta * cl["r2"]
    es = [edau(bR + xx, d) for xx in xs]
    a2.plot(bR + xs, es, ls, color=DAU, lw=1.2, label=r"$\eta$ = " + lab)
a2.axhline(cl["F"], color=GREY, lw=0.7, ls=":"); a2.text(bR - 5.8, cl["F"] + 0.006, "floor $F$", color=GREY, fontsize=7)
a2.axvline(bR, color=GREY, lw=0.5)
a2.set_xlabel("sensor depth $b$ (cm)"); a2.set_ylabel("daughter-only error $e/E$")
a2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncols=3, fontsize=7, title="relative noise per channel (MR)", title_fontsize=7)
a2.margins(x=0.02)
panel_letter(a2, "b")
save(fig, "fig2_blind")
check_figure(fig, str(HERE / "fig2_blind.pdf"), final_width_in=W, min_pt=7)
plt.close(fig)

# ---------------------------------------------------------------- Fig 3: value of the daughter channel
rs = json.load(open(_find("flux_fig3.json")))  # flux inlet
dep = rs["depths"]; un = rs["unequal"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.7), layout="constrained")
mk = {0.05: ("o", "-.", "5 %"), 0.01: ("s", "-", "1 %"), 0.001: ("^", "--", "0.1 %")}
for eta, (m, ls, lab) in mk.items():
    g = [100 * [r for r in un[k] if r["eta"] == eta][0]["gain"] for k in un]
    ra = [[r for r in un[k] if r["eta"] == eta][0] for k in un]
    a1.plot(dep, g, ls, marker=m, color=BOTH, ms=4, lw=1, label=r"MR, $\eta$ = " + lab)
    a2.plot(dep, [r["dau"] / r["par"] for r in ra], ls, marker=m, color=DAU, ms=4, lw=1, label=r"MR, $\eta$ = " + lab)
gma = [[r for r in rs["gain"]["beta=1,tc=1"] if abs(r["b"] - b) < 1e-9 and r["d"] == 0.01][0] for b in dep]
a1.plot(dep, [100 * r["gain"] for r in gma], ":", marker="D", mfc="w", color="k", ms=4, lw=1, label=r"MA, $\delta/E=10^{-2}$")
a2.plot(dep, [r["dau"] / r["par"] for r in gma], ":", marker="D", mfc="w", color="k", ms=4, lw=1, label=r"MA, $\delta/E=10^{-2}$")
a2.axhline(1, color=GREY, lw=0.6)
for a in (a1, a2):
    a.axvline(15.259, color=GREY, lw=0.5, ls=":")
    a.set_xlabel("sensor depth $b$ (cm)")
a1.set_ylabel("error reduction from adding\nthe daughter (%)"); a2.set_ylabel(r"$e_{\rm daughter}/e_{\rm parent}$")
a1.text(15.6, 16.5, "$b_1$", color=GREY, fontsize=7)
a1.legend(fontsize=7, loc="upper right"); a1.margins(0.04); a2.margins(0.04)
panel_letter(a1, "a"); panel_letter(a2, "b")
save(fig, "fig3_channels")
check_figure(fig, str(HERE / "fig3_channels.pdf"), final_width_in=W, min_pt=7)
plt.close(fig)

# ---------------------------------------------------------------- Fig 4: misspecification (nu = 1)
dl = np.array([1e-2, 1e-3, 1e-4, 1e-6, 1e-8])
f4 = json.load(open(_find("flux_fig4.json"))); dl = np.array(f4["dl"]); e0, ep, em = f4["e0"], f4["ep"], f4["em"]  # flux inlet
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.7), layout="constrained")
a1.loglog(dl, e0, "-o", color=PAR, ms=4, lw=1, label="correct model")
a1.loglog(dl, ep, "--^", color=PAR, ms=4, lw=1, label=r"$\tilde R_1=1.3R_1$")
a1.loglog(dl, em, ":v", color=PAR, ms=4, lw=1, label=r"$\tilde R_1=0.7R_1$")
a1.axhline(1, color=GREY, lw=0.6); a1.text(2e-8, 1.06, "estimate $\\equiv 0$", color=GREY, fontsize=7)
a1.invert_xaxis(); a1.set_xlabel(r"noise level $\delta/E$"); a1.set_ylabel(r"worst-case error $\tilde e/E$")
a1.legend(fontsize=7, loc="upper left"); panel_letter(a1, "a")
E6 = f4["Da_sweep"]
for pert, ls in (("kap1+30%", "-"), ("kap1-30%", "--")):
    for dd, m in ((1e-4, "o"), (1e-8, "s")):
        rows = [r for r in E6 if r["pert"] == pert and r["delta"] == dd]
        lab = (r"$\tilde\kappa_1=1.3\kappa_1$" if "+" in pert else r"$\tilde\kappa_1=0.7\kappa_1$") + r", $\delta/E=10^{%d}$" % int(np.log10(dd))
        a2.plot([r["Da1"] for r in rows], [r["e_mis"] / r["e_opt"] for r in rows], ls, marker=m, color=PAR, ms=4, lw=1, mfc="w" if dd == 1e-4 else PAR, label=lab)
a2.axhline(1, color=GREY, lw=0.6)
a2.set_xlabel(r"Damköhler number $\mathrm{Da}_1=\kappa_1 b/v$"); a2.set_ylabel(r"$\tilde e/e$")
a2.legend(fontsize=7, loc="upper left"); a2.margins(0.05); panel_letter(a2, "b")
save(fig, "fig4_misspec")
check_figure(fig, str(HERE / "fig4_misspec.pdf"), final_width_in=W, min_pt=7)
plt.close(fig)

# ---------------------------------------------------------------- Fig 5: fastest path map
E2 = json.load(open(_find("E2.json", "quick")))
rr = np.array(E2["pathmap_ratios"]); Mp = np.array(E2["pathmap"])
from matplotlib.colors import ListedColormap
fig, ax = plt.subplots(figsize=(3.4, 3.0))
ax.pcolormesh(rr, rr, Mp.T, cmap=ListedColormap([PAR, BOTH, DAU, "k"]), vmin=-0.5, vmax=3.5, shading="nearest", rasterized=True)
ax.set_xscale("log"); ax.set_yscale("log")
from matplotlib.ticker import FixedLocator, NullLocator
for axis in (ax.xaxis, ax.yaxis):
    axis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2, 4])); axis.set_minor_locator(NullLocator())
ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"]); ax.set_yticklabels(["0.25", "0.5", "1", "2", "4"])
ax.set_xlabel(r"$R_{2,1}/R_{1,1}$ (layer 1)"); ax.set_ylabel(r"$R_{2,2}/R_{1,2}$ (layer 2)")
ax.text(0.28, 2.3, "path (1,1):\nparent to sensor", color="w", fontsize=7)
ax.text(0.28, 0.3, "path (2,2):\ndaughter from inlet", color="w", fontsize=7)
ax.text(1.25, 0.3, "path (1,2):\nconvert at $a$", color="w", fontsize=7)
save(fig, "fig5_pathmap")
check_figure(fig, str(HERE / "fig5_pathmap.pdf"), final_width_in=3.5, min_pt=7)
plt.close(fig)
print("done")
