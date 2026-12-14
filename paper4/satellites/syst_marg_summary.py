"""Summary of the analysis-choice marginalisation (syst_marg.py output; referee point A2).
Delta = (-2 ln L)_LCDM - (-2 ln L)_TC, positive favours TC, each model at its own best normalisation and shared sigma_b.
Stated priors on the choices:
  estimator: per-galaxy apertures 0.5, whole-galaxy dispersions 0.3, Wolf mass at r_1/2 0.2
  Lambda-CDM halos: cuspy 0.4, coreNFW in the star-forming dwarfs 0.4, Di Cintio et al. everywhere 0.2
  rotation weight k: 1/3 and 1/2, 0.5 each;  rotation threshold: ln B > 1 0.7, ln B > 3 0.3
Method A: the prior-weighted distribution of Delta over the 36 combinations.
Method B: estimator and halo profile are treated as discrete nuisances of each model, and the likelihood is marginalised over
  them (same data), -2 ln sum_c w_c L_c, within each rotation setting; the rotation settings change the data (sigma_eff),
  so their Deltas are prior-averaged. Both are repeated with equal priors."""
import json, os, itertools, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, os.environ.get('MARG_FILE', 'syst_marg_runs.json'))))
EST = ('aperture', 'whole', 'wolf'); CORE = ('none', 'cnfw', 'dc14'); K = ('0.3333333', '0.5'); THR = ('1', '3')
PRI = dict(est=dict(aperture=0.5, whole=0.3, wolf=0.2), core=dict(none=0.4, cnfw=0.4, dc14=0.2),
           k={'0.3333333': 0.5, '0.5': 0.5}, thr={'1': 0.7, '3': 0.3})
EQ = dict(est={e: 1/3 for e in EST}, core={c: 1/3 for c in CORE}, k={k: 0.5 for k in K}, thr={t: 0.5 for t in THR})
def wq(x, w, q):
    o = np.argsort(x); cw = np.cumsum(w[o]) - 0.5*w[o]; return np.interp(q, cw/w.sum(), x[o])
def summary(pri, lab):
    keys = list(itertools.product(EST, CORE, K, THR))
    d = np.array([R['|'.join(k)]['L'] - R['|'.join(k)]['TC'] for k in keys])
    w = np.array([pri['est'][e]*pri['core'][c]*pri['k'][k]*pri['thr'][t] for e, c, k, t in keys]); w /= w.sum()
    print(f"{lab}: Method A (prior-weighted over 36 combinations): mean {np.sum(w*d):+.1f}, median {wq(d, w, 0.5):+.1f}, "
          f"68% {wq(d, w, 0.16):+.1f} to {wq(d, w, 0.84):+.1f}, 95% {wq(d, w, 0.025):+.1f} to {wq(d, w, 0.975):+.1f}; "
          f"prior weight favouring LCDM {w[d < 0].sum():.2f}; full range {d.min():+.1f} to {d.max():+.1f}")
    out = []
    for k, t in itertools.product(K, THR):
        def marg(model):
            v = np.array([R[f'{e}|{c}|{k}|{t}'][model] for e in EST for c in CORE])
            wc = np.array([pri['est'][e]*pri['core'][c] for e in EST for c in CORE]); wc /= wc.sum()
            m0 = v.min(); return m0 - 2*np.log(np.sum(wc*np.exp(-(v - m0)/2)))
        out.append((pri['k'][k]*pri['thr'][t], marg('L') - marg('TC'), k, t))
    wk = np.array([o[0] for o in out]); dk = np.array([o[1] for o in out])
    print(f"   Method B (likelihood-marginalised over estimator and halo profile): " +
          ", ".join(f"k={float(o[2]):.2f}, lnB>{o[3]}: {o[1]:+.1f}" for o in out) + f"; prior-weighted {np.sum(wk*dk)/wk.sum():+.1f}")
    return d, w
if __name__ == "__main__":
    d, w = summary(PRI, 'Stated priors'); summary(EQ, 'Equal priors ')
    ad = R['aperture|none|0.3333333|1']; print(f"adopted row: TC {ad['TC']:.2f}, LCDM {ad['L']:.2f}, Delta {ad['L'] - ad['TC']:+.2f}" + (f", shared intrinsic scatter {ad['f']:.3f}" if 'f' in ad else ''))
    print("\nAll 36 combinations, Delta (positive favours TC):")
    for e in EST:
        for c in CORE:
            print(f"  {e:9s} {c:5s}: " + "  ".join(f"k={float(k):.2f},lnB>{t}: {R[f'{e}|{c}|{k}|{t}']['L'] - R[f'{e}|{c}|{k}|{t}']['TC']:+6.1f}" for k in K for t in THR))
