"""Paper I reproduction driver.

Reruns every script behind a committed Paper I output and every Paper I figure, then compares each result with the
committed copy. Run it in a fresh clone after ./setup_paths.sh:

    git clone <repo> tclrit && cd tclrit && ./setup_paths.sh && python3 paper1/reproduce.py [-j 4]

Text outputs are compared byte for byte. Figures are compared pixel by pixel (PNG metadata such as the matplotlib
version string is ignored). A summary is printed and written to paper1/reproduce.report; the exit status is the number
of outputs that differ or failed. Nothing committed is changed: reruns go to a scratch directory and the committed
files are restored afterwards.
"""
import os, sys, subprocess, shutil, tempfile, filecmp, glob, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
J = int(sys.argv[sys.argv.index('-j') + 1]) if '-j' in sys.argv else 4
TIMEOUT = int(os.environ.get('REPRO_TIMEOUT', 7200))   # rinf_check.py alone takes > 30 min
PY = [sys.executable, '-W', 'ignore']

# Outputs whose command is not "python3 <same name>.py" in the output's own directory.
SPECIAL = {
    'rinf_scan_0.5.out': (PY + ['rinf_scan.py', '0.5'], HERE),
    'rinf_scan_1.0.out': (PY + ['rinf_scan.py', '1.0'], HERE),
    'rinf_scan_2.0_exact.out': (PY + ['rinf_scan_exact.py'], HERE),
}
OPTIONA = 'optionA'           # the eight optionA/F*_*.out files come from one shell driver
FIGS = [('I0', 'I0_phase_diagram.png'), ('I1', 'I1_dust_point.png'), ('I2', 'I2_w_of_a.png'),
        ('I4', 'I4_droplet_energy.png'), ('I5', 'I5_sigma_velocity.png'), ('I6', 'I6_sigma_TD.png'),
        ('I7', 'I7_planck_profile.png')]


def tracked_outputs():
    r = subprocess.run(['git', 'ls-files', 'paper1/*.out'], cwd=REPO, capture_output=True, text=True, check=True)
    return sorted(l for l in r.stdout.split() if l)


def jobs(outs):
    """One job per command: (label, argv, cwd, [outputs it produces])."""
    J_ = []; seen_optionA = False
    for o in outs:
        rel = os.path.relpath(os.path.join(REPO, o), HERE); name = os.path.basename(o); d = os.path.dirname(os.path.join(REPO, o))
        if rel.startswith(OPTIONA + os.sep):
            if not seen_optionA:
                J_.append(('optionA/run_optionA.sh', ['sh', 'run_optionA.sh'], os.path.join(HERE, OPTIONA),
                           [x for x in outs if os.path.relpath(os.path.join(REPO, x), HERE).startswith(OPTIONA + os.sep)]))
                seen_optionA = True
            continue
        if name in SPECIAL:
            argv, cwd = SPECIAL[name]; J_.append((rel, argv, cwd, [o])); continue
        script = os.path.join(d, name[:-4] + '.py')
        if not os.path.exists(script):
            J_.append((rel, None, d, [o])); continue
        J_.append((rel, PY + [os.path.basename(script)], d, [o]))
    return J_


def run(job, ref):
    label, argv, cwd, outs = job
    if argv is None:
        return [(o, 'NO SCRIPT', '') for o in outs], 0.0
    for o in outs:                                   # remove the committed copy so a script that writes its own file is seen
        os.remove(os.path.join(REPO, o))
    t = time.time()
    try:
        p = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=TIMEOUT); rc, stdout = p.returncode, p.stdout
        err = p.stderr.strip().splitlines()[-1:] if p.returncode else []
    except subprocess.TimeoutExpired:
        rc, stdout, err = 'timeout', '', []
    dt = time.time() - t; res = []
    for o in outs:
        f = os.path.join(REPO, o); r = os.path.join(ref, o)
        if not os.path.exists(f):                    # script printed rather than wrote
            open(f, 'w').write(stdout)
        if rc not in (0,):
            res.append((o, f'FAILED ({rc}) ' + ' '.join(err), ''))
        elif filecmp.cmp(f, r, shallow=False):
            res.append((o, 'identical', ''))
        else:
            d = subprocess.run(['diff', r, f], capture_output=True, text=True).stdout
            res.append((o, 'DIFFERS', d))
        shutil.copy(f, os.path.join(ref, 'rerun', o.replace('/', '__')))
        shutil.copy(r, f)                             # restore the committed copy
    return res, dt


def figures(ref):
    import numpy as np, matplotlib.image as mpimg
    work = os.environ.get('TCLRIT_WORK') or os.path.join(REPO, '.work'); out = []
    for i, fn in FIGS:
        p = subprocess.run(PY + ['make_figs.py', i], cwd=os.path.join(REPO, 'figures'), capture_output=True, text=True, timeout=TIMEOUT)
        new = os.path.join(work, 'figs', fn); old = os.path.join(REPO, 'figures', fn)
        if p.returncode or not os.path.exists(new):
            out.append((f'figures/{fn}', f'FAILED ({p.returncode})', p.stderr.strip().splitlines()[-1] if p.stderr.strip() else '')); continue
        a, b = mpimg.imread(old), mpimg.imread(new)
        if a.shape != b.shape: out.append((f'figures/{fn}', 'DIFFERS', f'size {a.shape} vs {b.shape}')); continue
        n = int((np.abs(a - b) > 0).any(axis=-1).sum())
        out.append((f'figures/{fn}', 'identical (pixels)' if n == 0 else 'DIFFERS', '' if n == 0 else f'{n} pixels differ'))
    # Figure 1 (redrawn version) writes into figures/ itself
    old = os.path.join(REPO, 'figures', 'I_flow.png'); keep = os.path.join(ref, 'I_flow.png'); shutil.copy(old, keep)
    p = subprocess.run(PY + ['flow_I0.py'], cwd=os.path.join(REPO, 'figures'), capture_output=True, text=True, timeout=TIMEOUT)
    a, b = mpimg.imread(keep), mpimg.imread(old); shutil.copy(keep, old)
    n = int((np.abs(a - b) > 0).any(axis=-1).sum()) if a.shape == b.shape else -1
    out.append(('figures/I_flow.png', 'identical (pixels)' if n == 0 and not p.returncode else 'DIFFERS', '' if n == 0 else f'{n} pixels'))
    return out


def main():
    outs = tracked_outputs(); ref = tempfile.mkdtemp(prefix='p1ref_'); os.makedirs(os.path.join(ref, 'rerun'))
    for o in outs:
        os.makedirs(os.path.dirname(os.path.join(ref, o)), exist_ok=True); shutil.copy(os.path.join(REPO, o), os.path.join(ref, o))
    js = jobs(outs)
    # optionA copies paper1 while it runs, so it goes first and alone; the rinf scans share td3_*.npy (read only).
    first = [j for j in js if j[0].startswith('optionA')]; rest = [j for j in js if not j[0].startswith('optionA')]
    results = []; t0 = time.time()
    for j in first:
        r, dt = run(j, ref); results += [(x, dt) for x in r]; print(f'{j[0]}: {dt:.0f} s', flush=True)
    with ThreadPoolExecutor(J) as ex:
        for j, (r, dt) in zip(rest, ex.map(lambda j: run(j, ref), rest)):
            results += [(x, dt) for x in r]; print(f'{j[0]}: {r[0][1]} ({dt:.0f} s)', flush=True)
    results += [(x, 0) for x in figures(ref)]
    ok = [r for (r, _) in results if r[1].startswith('identical')]; bad = [r for (r, _) in results if not r[1].startswith('identical')]
    lines = [f'Paper I reproduction: {len(ok)} of {len(results)} outputs identical '
             f'({len(results) - len(FIGS) - 1} text outputs from {len(js)} commands, {len(FIGS) + 1} figures); '
             f'{time.time() - t0:.0f} s with {J} workers']
    for o, s, d in sorted(r for (r, _) in results):
        lines.append(f'  {s:20s} {o}')
    for o, s, d in bad:
        if d: lines += [f'--- {o}', d.rstrip()]
    lines.append(f'reruns kept in {ref}/rerun')
    txt = '\n'.join(lines) + '\n'; open(os.path.join(HERE, 'reproduce.report'), 'w').write(txt); print(txt)
    sys.exit(len(bad))


if __name__ == '__main__':
    main()
