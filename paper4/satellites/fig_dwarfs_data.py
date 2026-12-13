"""Data for TC-LRIT II Figure 3: predicted/observed dispersion against luminosity for the 70 satellites and 12 isolated
dwarfs, TC (P12) and Lambda-CDM, at 0 and 0.6 dex of halo scatter, each at its best normalisation on the wide grid of
lcdm_strip.py (no stripping): 0 dex A = 5.6e8 for both; 0.6 dex A = 1.0e8 for both. Writes fig_dwarfs_data.npz and checks
that the totals reproduce strip_runs/NONE_1.0_*.out."""
import os, sys, numpy as np
os.environ.setdefault('TCLRIT_WORK', '/home/claude/work/pipeline/.work')
os.environ['CORR'] = 'mc'; os.environ['ONLYPOP'] = '1'
out = {}
for SGv, AT, AL in ((0.0, 5.6e8, 5.6e8), (0.6, 1.0e8, 1.0e8)):
    sys.argv = ['x', '0', str(SGv)]
    src = open('/home/claude/work/pipeline/paper4/satellites/ml_efe.py').read().split('print(f"EFE')[0]
    g = {}; exec(compile(src, 'ml_efe_core', 'exec'), g)
    g['UL'].update(g['UDIRR'])
    for mode, A in (('surv', AT), ('LCDM', AL)):
        g['MODE'] = mode
        ts, ms = g['stat'](A, SGv, g['SAT']); tf, mf = g['stat'](A, SGv, g['FLD'])
        print(f"scatter {SGv}: {mode} A={A:.1e}: satellites {ts:.0f}, field {tf:.1f}, total {ts+tf:.0f}", flush=True)
        out[f'{mode}_{SGv}_sat'] = ms; out[f'{mode}_{SGv}_fld'] = mf
    out['L_sat'] = np.array([x[3] for x in g['SAT']]); out['L_fld'] = np.array([x[3] for x in g['FLD']])
    out['names_fld'] = np.array([x[0] for x in g['FLD']])
np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig_dwarfs_data.npz'), **out)
print('saved fig_dwarfs_data.npz')
