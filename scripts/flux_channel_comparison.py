"""Channel comparison (Fig. 3) and misspecification (Fig. 4) with the flux (Robin) inlet, nu = 1.
Certified two-channel solver (twochannel.two_channel: convex elimination of lambda0, nested golden search,
LP-on-atoms lower bound) + 4x-refined dual check (refine_check); misspecified methods: exact worst case on the grid
(worst-case lemma, chainsideways.experiments.worst_case_linear) with the optimal multiplier from the convex solver.
Writes flux_fig3.json (same schema as prior_sensitivity.json), flux_fig4.json and a log.
"""
from _paths import RESDIR, SCRIPTS, DATA
import sys, json, time, numpy as np
import twochannel as bc
from onelayer import gamma, e_single
from chainsideways.experiments import worst_case_linear
from chainsideways.recovery import eopt_cvx
t0 = time.time()
OUT = RESDIR
log = open(OUT + 'flux_channel_comparison.log', 'w')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()
D, v, R, kap, y = bc.D, bc.v, bc.R, bc.kap, bc.y
_cl = json.load(open(RESDIR + 'rates_and_blind_zone.json'))['mr_robin']
B1R, W1R = _cl['b1'], _cl['w1']             # first blind depth with the flux inlet (15.259146 cm, 0.425582 1/h)
def G(b, w, Rv=R, kv=kap):
    return gamma(b, w, D, v, Rv, kv, y, 1.0, robin=True)
_pl = np.logspace(-13, -2, 400)
w = np.unique(np.concatenate([bc.wgrid(), W1R * (1 + np.linspace(-0.05, 0.05, 2001)), W1R * (1 + np.linspace(-1e-3, 1e-3, 801)), W1R * (1 + np.concatenate([-_pl, [0.0], _pl]))]))
T1 = np.ones_like(w)
DEPTHS = [5.0, 10.0, B1R, 20.0, 30.0]; DELTAS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
PRIORS = [(b_, t_) for b_ in (0.5, 1.0, 2.0) for t_ in (0.1, 1.0, 10.0)]
out = dict(inlet='flux (Robin)', depths=DEPTHS, deltas=DELTAS, gain={}, conv={}, unequal={}, interior={}, cert_b1={})
def tc_(g1, g2, T, pw, d1, d2, b, beta, tc):
    e, lo, l1, l2, l0 = bc.two_channel(g1, g2, T, pw, 1.0, d1, d2)
    up = bc.refine_check(lambda bb, ww: G(bb, ww), b, (lambda ww: np.ones_like(ww)) if T is T1 else None, w, beta, tc, 1.0, d1, d2, l1, l2) if T is T1 else e
    return max(e, up), lo
# ---- gain table, all priors (boundary target, MA = equal absolute noise)
for beta, tc in PRIORS:
    key = 'beta=%g,tc=%g' % (beta, tc); pw = bc.prior(w, beta, tc); rows = []
    for b in DEPTHS:
        g1, g2 = G(b, w)
        for d in DELTAS:
            ep, epl = tc_(g1, g2, T1, pw, d, None, b, beta, tc); ed, edl = tc_(g1, g2, T1, pw, None, d, b, beta, tc)
            eb, ebl = tc_(g1, g2, T1, pw, d, d, b, beta, tc)
            rows.append(dict(b=b, d=d, par=ep, par_low=epl, dau=ed, dau_low=edl, both=eb, both_low=ebl, gain=1 - eb / ep))
    out['gain'][key] = rows
    P(key, 'max rel cert gap: %.1e' % max((r['both'] - r['both_low']) / r['both'] for r in rows), '(%.0fs)' % (time.time() - t0))
    for b in DEPTHS:
        rr = [r for r in rows if r['b'] == b]
        P('  b=%6.3f gain%%: ' % b + ' '.join('%5.2f' % (100 * r['gain']) for r in rr) + ' | dau/par: ' + ' '.join('%.3f' % (r['dau'] / r['par']) for r in rr))
# ---- interior target x0 = b/2, base prior (MA)
pw = bc.prior(w, 1.0, 1.0)
for b in DEPTHS:
    g1, g2 = G(b, w); T = G(b / 2, w)[0]; rr = []
    for d in DELTAS[:3]:
        ep = bc.two_channel(g1, g2, T, pw, 1.0, d, None)[0]; eb = bc.two_channel(g1, g2, T, pw, 1.0, d, d)[0]
        rr.append(dict(d=d, par=ep, both=eb, gain=1 - eb / ep))
    out['interior'][str(b)] = rr
    P('interior x0=b/2 b=%6.3f gain%% (1e-2,1e-3,1e-4): ' % b + ' '.join('%.2f' % (100 * r['gain']) for r in rr))
# ---- conversion delta <-> relative noise, and MR (equal relative noise)
fh = bc.pulse_hat(w); nf = bc.l2w(np.sqrt(pw) * fh, w)
for b in DEPTHS:
    g1, g2 = G(b, w); r1 = bc.l2w(g1 * fh, w) / nf; r2 = bc.l2w(g2 * fh, w) / nf
    out['conv'][str(b)] = dict(r1=r1, r2=r2); rr = []
    for eta in [5e-2, 1e-2, 1e-3]:
        d1, d2 = eta * r1, eta * r2
        ep = tc_(g1, g2, T1, pw, d1, None, b, 1, 1)[0]; ed = tc_(g1, g2, T1, pw, None, d2, b, 1, 1)[0]; eb = tc_(g1, g2, T1, pw, d1, d2, b, 1, 1)[0]
        rr.append(dict(eta=eta, d1=d1, d2=d2, par=ep, dau=ed, both=eb, gain=1 - eb / ep))
    out['unequal'][str(b)] = rr
    P('MR b=%6.3f r1=%.4f r2=%.4f: ' % (b, r1, r2) + ' '.join('eta=%g gain %.2f%% dau/par %.3f;' % (r['eta'], 100 * r['gain'], r['dau'] / r['par']) for r in rr))
# ---- certified values at b1 (MA, base prior), high precision
g1, g2 = G(B1R, w)
for d in [1e-3, 1e-5, 1e-7, 1e-9]:
    ep = tc_(g1, g2, T1, pw, d, None, B1R, 1, 1); eb = tc_(g1, g2, T1, pw, d, d, B1R, 1, 1); ed = tc_(g1, g2, T1, pw, None, d, B1R, 1, 1)
    out['cert_b1'][str(d)] = dict(par=ep, dau=ed, both=eb, gain=1 - eb[0] / min(ep[0], ed[0]))
    P('b1 MA d=%g: par [%.5f,%.5f] dau [%.5f,%.5f] both [%.5f,%.5f] gain %.2f%%' % (d, ep[1], ep[0], ed[1], ed[0], eb[1], eb[0], 100 * (1 - eb[0] / min(ep[0], ed[0]))))
out['F_base'] = (1 + W1R ** 2) ** -0.5
json.dump(out, open(OUT + 'flux_fig3.json', 'w'), indent=1)
# ---- Fig 4: misspecification, parent channel, b = 20, kappa held fixed (as the Dirichlet figure)
om = w; T = np.ones_like(om, dtype=complex)
def method(Gm, d):
    e, lam, _ = eopt_cvx(om, np.ones_like(om), [abs(Gm) ** 2], 1., [d], 1.)
    return e, lam[0] * np.conj(Gm) / (lam['prior'] * (1 + om ** 2) + lam[0] * abs(Gm) ** 2)
fig4 = dict(inlet='flux (Robin)', dl=[1e-2, 1e-3, 1e-4, 1e-6, 1e-8], e0=[], ep=[], em=[], ep_kRk=[], em_kRk=[], Da_sweep=[])
Gt = G(20., om)[0]
for d in fig4['dl']:
    e0, _ = method(Gt, d); fig4['e0'].append(e0)
    for key, Rf, kf in [('ep', 1.3, 1.0), ('em', 0.7, 1.0), ('ep_kRk', 1.3, 1.3), ('em_kRk', 0.7, 1.3 * 0 + 0.7)]:
        Gm = G(20., om, [R[0] * Rf, R[1]], [kap[0] * kf, kap[1]])[0]
        _, a = method(Gm, d); fig4[key].append(worst_case_linear(om, T, Gt, a, 1., d, 1.)[0])
    P('fig4a d=%g: e0 %.4f | R+30%% %.3f (kRk %.3f) | R-30%% %.3f (kRk %.3f)' % (d, fig4['e0'][-1], fig4['ep'][-1], fig4['ep_kRk'][-1], fig4['em'][-1], fig4['em_kRk'][-1]))
for k1 in [0.01, 0.05, 0.1, 0.15]:
    Gt_ = G(20., om, R, [k1, 0.1])[0]
    for pert, f in (('kap1+30%', 1.3), ('kap1-30%', 0.7)):
        Gm = G(20., om, R, [k1 * f, 0.1])[0]
        for d in (1e-4, 1e-8):
            e_true, _ = method(Gt_, d); _, a = method(Gm, d)
            em_ = worst_case_linear(om, T, Gt_, a, 1., d, 1.)[0]
            fig4['Da_sweep'].append(dict(Da1=k1 * 20.0, pert=pert, delta=d, e_opt=e_true, e_mis=em_))
            P('fig4b Da1=%.1f %s d=%g: e %.4f e~ %.4f ratio %.4f' % (k1 * 20, pert, d, e_true, em_, em_ / e_true))
json.dump(fig4, open(OUT + 'flux_fig4.json', 'w'), indent=1)
P('done %.0fs' % (time.time() - t0))
