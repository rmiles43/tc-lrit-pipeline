import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np
from scipy.integrate import cumulative_trapezoid as ctz
src=open(WORK+'/rev6/sat_surv.py').read()
src=src.split('print("N =",len(rows))')[0]
src=src.replace("""        if mode=='TC': g=gT
        else:""","""        if mode=='TC': g=gT
        elif mode=='local':
            Mph_t=np.interp(rt,r,Mph); Md_t=nfw_M(rt,Mp,c)
            if Md_t>Mph_t:
                rd=np.gradient(Md,r); rp=np.gradient(Mph,r); s=np.maximum(rd-rp,0)*(r<=rt)
                Ms_=ctz(s,r,initial=0); Ms_=Ms_*(Md_t-Mph_t)/max(Ms_[-1],1e-30)
                g=gT+G*Ms_*Ms/(r*kpc)**2
            else: g=gT
        else:""")
exec(src)
def run(rws,lab):
    global rows
    rows=rws
    out={}
    for mode in ('LCDM','surv','local'):
        best=min(((stats(A,mode)[0],A) for A in np.logspace(4.5,10,23)))
        chi,med,rat=stats(best[1],mode)
        L=np.array([x[3] for x in rows]); cl=L>1e5
        print(f"[{lab}] {mode:6s} best A={best[1]:.1e} chi2={chi:.0f} median {med:.2f} | classical {np.median(rat[cl]):.2f} ultra-faint {np.median(rat[~cl]):.2f}",flush=True)
        out[mode]=(chi,med,best[1],rat)
    return out
R72=list(rows)
o72=run(R72,'72')
drop=[x[0] for x in R72 if x[0].lower().replace(' ','') in ('draco','draco1','ursaminor','ursaminor1','canesvenatici','canesvenatici1','canesvenaticii','cvn1','cvni')]
print('dropped',drop)
R69=[x for x in R72 if x[0] not in drop]
o69=run(R69,str(len(R69)))
from scipy.stats import spearmanr
rows=R72; L=np.array([x[3] for x in rows])
for mode,A in (('TC',1e6),('surv',o72['surv'][2]),('LCDM',o72['LCDM'][2])):
    rat=stats(A,mode)[2]; print(mode,'72 Spearman(pred/obs, L)=',round(spearmanr(rat,L)[0],2), 'chi2',round(stats(A,mode)[0]))
