#!/usr/bin/env python3
"""Reproduce the numbers, tables and figures of the paper.

  python run_all.py                 quick mode (default): key numbers of the paper, about 2 min on 2 cores
  python run_all.py --full          every script (hours on 2 cores; see README for the time of each job)
  python run_all.py --compare       quick mode, then check every number listed in expected/paper_numbers.json
  python run_all.py --compare-only  only the check, on existing results
  options: -j N (parallel jobs, default 2), --only job1,job2 (full mode), --figures (also redraw Figs 1-5)

Outputs: results/quick/ (quick), results/full/ (full).  For numbers produced only by --full, --compare reads
results/full/<file> if it exists and otherwise the stored output in results_reference/full/<file> (marked "stored").
No reported number depends on an LP solver; the scripts that call scipy's HiGHS are marked CROSS-CHECK below.
"""
import argparse, json, os, re, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'src'))
QUICK = os.path.join(HERE, 'results', 'quick')
FULL = os.path.join(HERE, 'results', 'full')
REF = os.path.join(HERE, 'results_reference')

# ------------------------------------------------------------------ full-mode jobs: (script, args, stdout file, env, phase, note)
JOBS = [
    ('robin_inlet.py', [], None, {}, 1, 'one-layer flux-inlet blind depths, shift'),
    ('robin_two_layer_check.py', [], 'robin_two_layer_check.out', {}, 1, 'two-layer Robin closed form vs brute force (dps 40)'),
    ('robin_two_layer_check.py', [], 'robin_two_layer_check_dps120.out', {'DPS': '120'}, 1, 'same, 120 digits (SM 1.6e-89)'),
    ('near_blind_band.py', [], None, {}, 1, 'near-blind band (Dirichlet)'),
    ('identifiability_ci.py', ['150', '40', 'nitrif', '20261225', 'vG:50:0.01', 'vG:200:0.01', 'vG:200:0.05'], 'identifiability_ci_nitrif.log', {}, 1, 'Table tab:clock, nitrification'),
    ('identifiability_ci.py', ['150', '40', 'disp', '20261225', 'disp:50:0.01', 'disp:200:0.01'], 'identifiability_ci_disp.log', {}, 1, 'Table tab:clock, dispersive'),
    ('identifiability_ci.py', ['100', '30', 'nitrif_allfreq', '20261233', 'vG:50:0.01', 'vG:200:0.01', 'vG:200:0.05'], 'identifiability_ci_nitrif_allfreq.log', {'E5_THR': '0'}, 1, 'all frequencies'),
    ('identifiability_ci.py', ['100', '30', 'disp_allfreq', '20261233', 'disp:50:0.01', 'disp:200:0.01'], 'identifiability_ci_disp_allfreq.log', {'E5_THR': '0'}, 1, 'all frequencies'),
    ('misspecification.py', [], None, {}, 1, 'misspecification, two layers, nu < 1, omitted species'),
    ('semi_synthetic.py', ['200'], 'semi_synthetic.log', {}, 1, 'semi-synthetic column; needs data/HydroShare_Ghanbarian2025_BTC.xlsx'),
    ('causal_class.py', [], 'causal_class.out', {}, 1, 'causal / nonnegative classes'),
    ('rates_and_blind_zone.py', [], None, {}, 1, 'Hoelder exponents, MR blind zone (Robin), two-layer Robin table'),
    ('prior_sensitivity.py', [], None, {}, 1, 'prior sensitivity (Dirichlet)'),
    ('kd_coupling_outlet.py', [], 'kd_coupling_outlet.out', {}, 1, 'kappa = R k, finite outlet'),
    ('tie_check.py', [], 'tie_check.out', {}, 1, 'Lemma T check'),
    ('lp_failure_demo.py', [], 'lp_failure_demo.out', {}, 1, 'CROSS-CHECK: HiGHS full-grid LP failure illustration (uses scipy HiGHS)'),
    ('symbol_bruteforce.py', [], 'symbol_bruteforce.txt', {}, 1, 'transfer-symbol lemma brute force (7e-35)'),
    ('blind_depths.py', [], 'blind_depths.txt', {}, 1, 'blind depths, mpmath symbol (second implementation)'),
    ('fastest_path_coefficients.py', [], 'fastest_path_coefficients.txt', {}, 1, 'fastest-path theorem coefficients'),
    ('interface_coefficient_sign.py', [], 'interface_coefficient_sign.txt', {}, 1, 'sign of interface coefficient'),
    ('interface_coefficient_symbolic.py', [], 'interface_coefficient_symbolic.txt', {}, 1, 'symbolic check (sympy)'),
    ('grid_lp_crosscheck.py', [], 'grid_lp_crosscheck.txt', {}, 1, 'CROSS-CHECK: grid LP with certificate (uses scipy HiGHS); numbers re-derived without LP in paper_quick'),
    ('spectral_ratio.py', [], 'spectral_ratio.txt', {}, 1, 'identifiability proposition'),
    ('misspecification_direction.py', [], 'misspecification_direction.txt', {}, 1, 'misspecification theorem'),
    ('limiting_bias.py', [], 'limiting_bias.txt', {}, 1, 'B_inf'),
    ('layer1_blind_depths.py', [], 'layer1_blind_depths.txt', {}, 1, 'blind depths created by layer 1'),
    ('rates_crosscheck.py', [], 'rates_crosscheck.txt', {}, 1, 'CROSS-CHECK: second implementation of rate and blind-depth numbers (grid LP, scipy HiGHS)'),
    ('flipflop_and_sorption.py', [], 'flipflop_and_sorption.txt', {}, 1, 'CROSS-CHECK: flip-flop at R1 = R2 and PPDB sorption sensitivity (grid LP, scipy HiGHS)'),
    ('near_blind_band_local.py', [], None, {}, 2, 'band width with local grids (needs near_blind_band.json)'),
    ('flux_channel_comparison.py', [], None, {}, 2, 'Figs 3-4 data, flux inlet (needs rates_and_blind_zone.json)'),
    ('E1_full', [], None, {}, 1, 'transfer-symbol lemma checks incl. FV/L1 h = 0.05 (chainsideways.experiments.e1, full)'),
]


def run_job(job):
    script, args, stdout, env, _, _ = job
    t0 = time.time()
    if script == 'E1_full':
        from chainsideways import experiments as X
        import tempfile, shutil
        d = tempfile.mkdtemp(); X.e1(d, quick=False)
        shutil.copy(os.path.join(d, 'E1.json'), os.path.join(FULL, 'E1_full.json'))
        return script, time.time() - t0, 0
    label = script + (' ' + args[2] if script == 'identifiability_ci.py' else '') + (' DPS=' + env['DPS'] if 'DPS' in env else '')
    e = dict(os.environ); e.update(env); e['CHAIN_RESDIR'] = FULL; e['MPLBACKEND'] = 'Agg'
    out = open(os.path.join(FULL, stdout), 'w') if stdout else subprocess.DEVNULL
    r = subprocess.run([sys.executable, os.path.join(HERE, 'scripts', script)] + args, stdout=out, stderr=subprocess.PIPE,
                       env=e, cwd=FULL, text=True)
    if r.returncode:
        sys.stderr.write('%s failed:\n%s\n' % (script, r.stderr[-2000:]))
    return label, time.time() - t0, r.returncode


def _quick_task(name):
    from chainsideways import experiments as X, paper_quick
    if name == 'paper_quick':
        paper_quick.run(QUICK, log=lambda *a: None)
    else:
        getattr(X, name)(QUICK, quick=True)
    return name


def quick(jobs):
    os.makedirs(QUICK, exist_ok=True)
    t0 = time.time()
    tasks = ['e3', 'paper_quick', 'e1', 'e4', 'e2', 'e6', 'e8', 'e5', 'e7']      # longest first
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for f in as_completed([ex.submit(_quick_task, t) for t in tasks]):
            print('  %-12s done at %5.1f s' % (f.result(), time.time() - t0), flush=True)
    print('quick mode finished in %.0f s' % (time.time() - t0))


def full(jobs, only):
    os.makedirs(FULL, exist_ok=True)
    sel = [j for j in JOBS if not only or j[0] in only or j[0].replace('.py', '') in only]
    for phase in (1, 2):
        todo = [j for j in sel if j[4] == phase]
        if 'semi_synthetic.py' in [j[0] for j in todo] and not os.path.exists(os.path.join(HERE, 'data', 'HydroShare_Ghanbarian2025_BTC.xlsx')):
            print('  skipping semi_synthetic.py: data/HydroShare_Ghanbarian2025_BTC.xlsx not found (see data/README.md)')
            todo = [j for j in todo if j[0] != 'semi_synthetic.py']
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            for f in as_completed([ex.submit(run_job, j) for j in todo]):
                s, dt, rc = f.result(); print('  %-34s %s in %6.0f s' % (s, 'ok' if rc == 0 else 'FAILED', dt), flush=True)


# ------------------------------------------------------------------ compare
def _load(name, kind):
    """kind 'E'/'Q': quick outputs; 'F'/'T': full outputs or stored reference."""
    if kind in 'EQ':
        p = os.path.join(QUICK, name); return (json.load(open(p)) if p.endswith('.json') else open(p).read()), 'quick'
    for base, lab in ((FULL, 'full'), (os.path.join(REF, 'full'), 'stored')):
        p = os.path.join(base, name)
        if os.path.exists(p):
            return (json.load(open(p)) if p.endswith('.json') else open(p).read()), lab
    raise FileNotFoundError(name)


def evaluate(src):
    kind, rest = src.split(':', 1)
    fname, expr = rest.split('|', 1)
    if kind == 'T':
        txt, lab = _load(fname, 'T')
        return max(float(g) for g in re.findall(expr, txt)), lab      # largest match
    J, lab = {}, None
    for f in fname.split('+'):
        x, lab = _load(f, kind)
        J = x if len(fname.split('+')) == 1 else {**J, **x}
    import numpy as np
    return float(eval(expr, {'np': np, 'mn': min, 'mx': max, 'abs': abs, 'len': len, 'sum': sum, 'list': list, 'float': float,
                             'int': int, 'zip': zip, 'min': min, 'max': max, 'round': round, 'J': J})), lab


def _q_expr(rest, Q):
    # "key" or "key/2" style expressions on quick keys
    m = re.match(r'([\w.+-]+?)(/\d+)?$', rest)
    v = Q[m.group(1)]
    return v / float(m.group(2)[1:]) if m.group(2) else v


def compare(verbose=False):
    rows = json.load(open(os.path.join(HERE, 'expected', 'paper_numbers.json')))
    Q = json.load(open(os.path.join(QUICK, 'paper_quick.json'))) if os.path.exists(os.path.join(QUICK, 'paper_quick.json')) else None
    bad, counts, report = [], {'quick': 0, 'full': 0, 'stored': 0}, []
    for r in rows:
        try:
            if r['src'].startswith('Q:'):
                if Q is None: raise FileNotFoundError('results/quick/paper_quick.json (run quick mode)')
                x, lab = _q_expr(r['src'][2:], Q), 'quick'
            else:
                x, lab = evaluate(r['src'])
        except Exception as ex:
            bad.append((r, None, 'ERROR %s: %s' % (type(ex).__name__, ex))); continue
        counts[lab] += 1
        ok = (x <= r['value'] + r['tol']) if r['kind'] == 'upper' else (abs(x - r['value']) <= r['tol'])
        report.append(dict(r, computed=x, origin=lab, ok=bool(ok)))
        if not ok:
            bad.append((r, x, lab))
    json.dump(report, open(os.path.join(HERE, 'results', 'compare_report.json'), 'w'), indent=1)
    print('compare: %d paper numbers checked (%d recomputed in quick mode, %d from full runs, %d from stored full-run outputs)'
          % (len(rows), counts['quick'], counts['full'], counts['stored']))
    for r, x, lab in bad:
        if x is None:
            print('  MISSING  %-26s %-10s %s  [%s]' % (r['where'], r['text'], lab, r['src']))
        else:
            print('  MISMATCH %-26s paper %-10s computed %-12.6g (%s; %s)%s' % (r['where'], r['text'], x, lab, r['src'], ('  note: ' + r['note']) if r['note'] else ''))
    print('compare result: %s' % ('OK, all numbers match' if not bad else '%d of %d do not match (listed above)' % (len(bad), len(rows))))
    return len(bad)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--quick', action='store_true'); g.add_argument('--full', action='store_true')
    g.add_argument('--compare-only', action='store_true')
    ap.add_argument('--compare', action='store_true')
    ap.add_argument('--figures', action='store_true')
    ap.add_argument('--only', default='')
    ap.add_argument('-j', type=int, default=2)
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    if a.compare_only:
        sys.exit(1 if compare() else 0)
    if a.full:
        full(a.j, [s for s in a.only.split(',') if s])
    quick(a.j) if not a.full or a.compare else None
    if a.figures:
        subprocess.run([sys.executable, os.path.join(HERE, 'figures', 'make_figs.py')], check=False)
    if a.compare:
        sys.exit(1 if compare() else 0)
