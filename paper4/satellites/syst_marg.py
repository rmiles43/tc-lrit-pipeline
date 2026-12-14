"""Marginalising the dwarf comparison over the analysis choices (referee point A2).
Every combination of estimator (per-galaxy apertures | whole-galaxy dispersions | Wolf), Lambda-CDM halo
(cuspy | coreNFW in the star-forming dwarfs | Di Cintio et al. 2014), rotation weight k (1/3 | 1/2) and rotation threshold
(ln B > 1 | > 3) is fitted with fit_shared.py (ELVES scatter, tidal cut, shared binary dispersion). Results go to
syst_marg_runs.json; syst_marg_summary.py combines them.  Usage: python3 syst_marg.py [njobs]"""
import os, sys, re, json, subprocess, itertools
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
AP = ("Fornax:1000000;Leo I:1000000;NGC 147:1000000;NGC 185:1000000;Draco:1000000;VV 124:1000000;Andromeda II:2.34;"
      "IC 1613:1.09;NGC 6822:1.44;Cassiopeia III:1.30;Andromeda VII:1.59;Andromeda XXI:1.59;Andromeda XXV:2.01")
EST = {'aperture': dict(EST='apgal', APGAL=AP), 'whole': dict(EST='apinf'), 'wolf': dict(EST='wolf')}
CORE = ('none', 'cnfw', 'dc14'); K = ('0.3333333', '0.5'); THR = ('1', '3')
SCR = os.environ.get('MARG_SCRIPT', 'fit_shared.py')
out = os.path.join(HERE, 'syst_marg_runs.json' if SCR == 'fit_shared.py' else 'syst_marg_scat_runs.json')
R = json.load(open(out)) if os.path.exists(out) else {}
def run(key):
    e, c, k, t = key
    env = dict(os.environ, CUT='pace', SCAT='elves', MMIN='8.0', ROTALL='1', ROT=t, ROTK=k, CORE=c, **EST[e])
    txt = subprocess.run([sys.executable, os.path.join(HERE, SCR)], env=env, capture_output=True, text=True).stdout
    if SCR == 'fit_shared.py':
        m = re.search(r"shared sigma_b = ([\d.]+) km/s: TC ([\d.]+) \(log A ([\d.]+);.*LCDM ([\d.]+) \(log A ([\d.]+);", txt)
        return '|'.join(key), dict(sb=float(m.group(1)), TC=float(m.group(2)), lT=float(m.group(3)), L=float(m.group(4)), lL=float(m.group(5)))
    m = re.search(r"shared f = ([\d.]+), sigma_b = ([\d.]+) km/s: TC ([\d.]+) \(log A ([\d.]+);.*LCDM ([\d.]+) \(log A ([\d.]+);", txt)
    return '|'.join(key), dict(f=float(m.group(1)), sb=float(m.group(2)), TC=float(m.group(3)), lT=float(m.group(4)), L=float(m.group(5)), lL=float(m.group(6)))
# build the cored tables first, one per estimator, so parallel jobs do not race to write them
first = [(e, c, K[0], THR[0]) for e in EST for c in CORE if c != 'none']
todo = [k for k in first if '|'.join(k) not in R]
for k in todo:
    kk, v = run(k); R[kk] = v; json.dump(R, open(out, 'w'), indent=1); print(kk, v, flush=True)
rest = [k for k in itertools.product(EST, CORE, K, THR) if '|'.join(k) not in R]
with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as ex:
    for kk, v in ex.map(run, rest):
        R[kk] = v; json.dump(R, open(out, 'w'), indent=1); print(kk, v, flush=True)
